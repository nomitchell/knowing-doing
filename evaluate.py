import torch
import numpy as np
import argparse
import os
import matplotlib.pyplot as plt
from scipy.optimize import minimize
from tqdm import tqdm
import math
import torch.nn as nn
import pymunk

from models import TFN, TFN_Aux, GNN, TFN_Slot
from simulator import PhysicsSimulator

# --- Core Diagnostic Functions ---

def run_model_rollout(model, context, steps, norm_stats=None):
    """Auto-regressively generate a trajectory from a context."""
    model.eval()
    device = next(model.parameters()).device
    generated_traj = context.clone()
    
    with torch.no_grad():
        for _ in range(steps):
            if isinstance(model, (TFN, TFN_Aux, TFN_Slot)):
                # Transformer models take sequence and predict next sequence
                pred_sequence = model(generated_traj.unsqueeze(0))
                if isinstance(model, TFN_Aux):
                    pred_sequence, _ = pred_sequence
                next_state = pred_sequence[0, -1, :].unsqueeze(0)
            elif isinstance(model, GNN):
                 # GNN predicts acceleration from the last state
                dt = 1/60.0
                last_state = generated_traj[-1, :]
                accel = model(generated_traj.unsqueeze(0)).squeeze(0) # This is normalized
                
                # Un-normalize the output before using it
                if norm_stats is not None:
                    mean = norm_stats['mean'].to(accel.device)
                    std = norm_stats['std'].to(accel.device)
                    accel = accel * std + mean
                
                # Integrate to get next state
                next_pos1 = last_state[0:2] + last_state[2:4] * dt + 0.5 * accel[0:2] * dt**2
                next_vel1 = last_state[2:4] + accel[0:2] * dt
                next_pos2 = last_state[4:6] + last_state[6:8] * dt + 0.5 * accel[2:4] * dt**2
                next_vel2 = last_state[6:8] + accel[2:4] * dt
                next_state = torch.cat([next_pos1, next_vel1, next_pos2, next_vel2]).unsqueeze(0)
            
            generated_traj = torch.cat([generated_traj, next_state], dim=0)
            
    return generated_traj.cpu().numpy()

def gravity_simulation(g, initial_state, steps, dt=1/60.0, m1=1.0, m2=1.0):
    """Simulates a trajectory with only the gravitational force."""
    sim = PhysicsSimulator()
    space = pymunk.Space()
    
    body1 = pymunk.Body(m1, pymunk.moment_for_circle(m1, 0, 5))
    body1.position = initial_state[0], initial_state[1]
    body1.velocity = initial_state[2], initial_state[3]
    space.add(body1)

    body2 = pymunk.Body(m2, pymunk.moment_for_circle(m2, 0, 5))
    body2.position = initial_state[4], initial_state[5]
    body2.velocity = initial_state[6], initial_state[7]
    space.add(body2)
    
    trajectory = [initial_state]
    for _ in range(steps - 1):
        sim._apply_forces(space, g, noise=None, wind_scale=0)
        space.step(dt)
        state = np.array([
            body1.position.x, body1.position.y, body1.velocity.x, body1.velocity.y,
            body2.position.x, body2.position.y, body2.velocity.x, body2.velocity.y
        ])
        trajectory.append(state)
    return np.array(trajectory)

def loss_fn(g_guess, target_trajectory, initial_state):
    """Calculates MSE between a simulated and a target trajectory."""
    g_guess = g_guess[0]
    simulated_traj = gravity_simulation(g_guess, initial_state, len(target_trajectory))
    return np.mean((target_trajectory - simulated_traj)**2)

def fit_implicit_g(model_trajectory):
    """Fit the gravitational equation to a trajectory to find the best g."""
    initial_state = model_trajectory[0, :]
    result = minimize(
        loss_fn,
        x0=[9.5],  # Initial guess for g
        args=(model_trajectory, initial_state),
        bounds=[(0, 30)] # Bounds for g
    )
    return result.x[0]

def generate_implicit_g_plot(model, model_path, test_data, context_k, plot_title, norm_stats=None):
    """The core diagnostic plot generation function."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # --- Updated Model Loading ---
    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    
    # --- FIX: Only load norm_stats from checkpoint if they weren't passed in ---
    # This prevents overwriting the special GNN stats.
    if norm_stats is None:
        norm_stats = checkpoint.get('norm_stats') 

    if norm_stats and 'mean' in norm_stats and 'std' in norm_stats:
        # This block is for TFN models, which use 8-dim state vectors
        mean = norm_stats['mean'].to(device)
        std = norm_stats['std'].to(device)
    else: # Handle old models or GNN case where state normalization is not needed here
        mean = torch.zeros(8, device=device)
        std = torch.ones(8, device=device)
        
    model.to(device)
    model.eval()

    actual_g_values = []
    implicit_g_values = []

    print(f"Generating implicit g plot for {plot_title}...")
    # The OOD test set is structured as a list of trajectories and a list of corresponding g_values
    trajectories = test_data['trajectories']
    g_values = test_data['g_values']

    unique_g = torch.unique(g_values)
    
    for g_val in tqdm(unique_g):
        # Find trajectories corresponding to this g_val
        indices = [i for i, g in enumerate(g_values) if g.item() == g_val.item()]
        
        for i in indices[:10]: # Use 10 samples per g value for speed
            traj = trajectories[i]
            is_gnn = isinstance(model, GNN)

            # --- FIX: Handle GNN and TFN data preparation differently ---
            if is_gnn:
                # GNNs take un-normalized state vectors as input
                context = traj[:context_k, :].to(device)
            else:
                # TFNs take normalized state vectors
                context = (traj[:context_k, :].to(device) - mean) / std
            
            # Generate the model's rollout
            model_rollout_output = run_model_rollout(model, context, steps=100, norm_stats=norm_stats)
            
            # For GNN, the output is already in real-space. For TFNs, it's normalized.
            if is_gnn:
                model_rollout = model_rollout_output
            else:
                # Un-normalize the TFN output trajectory
                model_rollout = model_rollout_output * std.cpu().numpy() + mean.cpu().numpy()

            # Fit for implicit g on the real-space trajectory
            implicit_g = fit_implicit_g(model_rollout[context_k:])
            
            actual_g_values.append(g_val.item())
            implicit_g_values.append(implicit_g)
    
    # Plotting
    plt.figure(figsize=(8, 8))
    plt.scatter(actual_g_values, implicit_g_values, alpha=0.7)
    plt.plot([9, 20], [9, 20], 'r--', label='y=x (Perfect Extrapolation)')
    plt.axvspan(9, 10, color='gray', alpha=0.2, label='Training Region')
    plt.xlabel("Actual g")
    plt.ylabel("Implicit g")
    plt.title(plot_title)
    plt.legend()
    plt.grid(True)
    plt.xlim(8.5, 20.5)
    plt.ylim(8, 20)
    
    plot_path = os.path.join('plots', f"{plot_title.replace(' ', '_')}.png")
    plt.savefig(plot_path)
    print(f"Plot saved to {plot_path}")
    plt.close()

# --- "Smoking Gun" Analysis Functions (Result 3) ---

def run_linear_probe(model_path, test_data_path, d_model, num_layers):
    """Result 3, Part 1: Train a linear probe to test 'knowing'."""
    print("Running Linear Probe analysis...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # --- Updated Model Loading ---
    checkpoint = torch.load(model_path, map_location=device)
    model = TFN_Aux(d_model=d_model, num_layers=num_layers)
    model.load_state_dict(checkpoint['model_state_dict'])
    norm_stats = checkpoint.get('norm_stats', {})
    mean = norm_stats.get('mean', torch.zeros(8)).to(device)
    std = norm_stats.get('std', torch.ones(8)).to(device)
    model.to(device)
    model.eval()

    # Load test data
    data = torch.load(test_data_path)
    trajectories = data['trajectories']
    g_values = data['g_values']
    
    # --- Get hidden states from the model ---
    all_hidden_states = []
    all_g_values = []
    with torch.no_grad():
        for i in tqdm(range(len(trajectories)), desc="Extracting hidden states"):
            # Normalize the context
            traj_normalized = (trajectories[i][:10].unsqueeze(0).to(device) - mean) / std
            
            # Manual forward pass to get hidden states
            src_embedded = model.embedding(traj_normalized) * math.sqrt(model.d_model)
            src_pos = model.pos_encoder(src_embedded)
            tgt_mask = nn.Transformer.generate_square_subsequent_mask(traj_normalized.size(1)).to(device)
            hidden_states = model.transformer_decoder(tgt=src_pos, memory=src_pos, tgt_mask=tgt_mask)
            
            mean_hidden = hidden_states.mean(dim=1).squeeze(0) # Mean pool over context
            all_hidden_states.append(mean_hidden.cpu())
            all_g_values.append(g_values[i])

    # --- Train the linear probe ---
    X = torch.stack(all_hidden_states)
    y = torch.tensor(all_g_values).unsqueeze(1)
    
    probe = nn.Linear(d_model, 1).to(device)
    optimizer = torch.optim.Adam(probe.parameters(), lr=1e-3)
    criterion = nn.MSELoss()

    for epoch in range(100): # Simple training loop
        optimizer.zero_grad()
        preds = probe(X.to(device))
        loss = criterion(preds, y.to(device))
        loss.backward()
        optimizer.step()

    print(f"Probe training complete. Final MSE: {loss.item():.4f}")

    # --- Plot Probe Accuracy vs. Actual g ---
    probe.eval()
    with torch.no_grad():
        final_preds = probe(X.to(device)).cpu().numpy().flatten()
    
    plt.figure(figsize=(8, 8))
    plt.scatter(y.numpy().flatten(), final_preds, alpha=0.7)
    plt.plot([9, 20], [9, 20], 'r--', label='y=x (Perfect Prediction)')
    plt.xlabel("Actual g")
    plt.ylabel("Probe Predicted g")
    plt.title("Linear Probe Accuracy vs. Actual g")
    plt.legend()
    plt.grid(True)
    
    plot_path = os.path.join('plots', 'Linear_Probe_Accuracy.png')
    plt.savefig(plot_path)
    print(f"Probe plot saved to {plot_path}")
    plt.close()


def run_activation_patching(target_model_path, source_model_path, test_data_path, d_model, num_layers, context_k=10):
    """Result 3, Part 2: Activation patching to test 'doing'."""
    print("Running Activation Patching experiment...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # --- Load Target Model (TFN+Aux) ---
    target_checkpoint = torch.load(target_model_path, map_location=device)
    target_model = TFN_Aux(d_model=d_model, num_layers=num_layers)
    target_model.load_state_dict(target_checkpoint['model_state_dict'])
    target_norm_stats = target_checkpoint.get('norm_stats', {})
    target_mean = target_norm_stats.get('mean', torch.zeros(8)).to(device)
    target_std = target_norm_stats.get('std', torch.ones(8)).to(device)
    target_model.to(device)
    target_model.eval()

    # --- Load Source Model (TFN-Clean) ---
    source_checkpoint = torch.load(source_model_path, map_location=device)
    source_model = TFN(d_model=d_model, num_layers=num_layers)
    source_model.load_state_dict(source_checkpoint['model_state_dict'])
    source_norm_stats = source_checkpoint.get('norm_stats', {})
    source_mean = source_norm_stats.get('mean', torch.zeros(8)).to(device)
    source_std = source_norm_stats.get('std', torch.ones(8)).to(device)
    source_model.to(device)
    source_model.eval()

    # --- Get Data ---
    data = torch.load(test_data_path)
    ood_g_val = 15.0 # Use g=15.0 as specified in the plan
    ood_indices = [i for i, g in enumerate(data['g_values']) if g == ood_g_val]
    if not ood_indices:
        raise ValueError(f"No trajectories found for g={ood_g_val} in the test set.")
    
    context_traj_unnormalized = data['trajectories'][ood_indices[0]][:context_k].unsqueeze(0).to(device)

    with torch.no_grad():
        # --- Run 2 (Get Source State from TFN-Clean) ---
        context_source_norm = (context_traj_unnormalized - source_mean) / source_std
        src_emb_s = source_model.embedding(context_source_norm) * math.sqrt(source_model.d_model)
        src_pos_s = source_model.pos_encoder(src_emb_s)
        tgt_mask_s = nn.Transformer.generate_square_subsequent_mask(context_source_norm.size(1)).to(device)
        h_k_clean = source_model.transformer_decoder(tgt=src_pos_s, memory=src_pos_s, tgt_mask=tgt_mask_s)
        
        # --- Run 3 (Patched Rollout) ---
        # Start with the normalized context for the target model
        generated_traj_norm = [(context_traj_unnormalized.squeeze(0) - target_mean) / target_std]
        
        for i in range(100): # Rollout 100 steps
            current_context_norm = torch.stack(generated_traj_norm).permute(1, 0, 2)

            # Manually perform the forward pass of the target model
            src_emb_t = target_model.embedding(current_context_norm) * math.sqrt(target_model.d_model)
            src_pos_t = target_model.pos_encoder(src_emb_t)
            tgt_mask_t = nn.Transformer.generate_square_subsequent_mask(current_context_norm.size(1)).to(device)
            hidden_states = target_model.transformer_decoder(tgt=src_pos_t, memory=src_pos_t, tgt_mask=tgt_mask_t)

            # --- THE PATCH ---
            # On the very first step of the rollout, overwrite the hidden state
            # with the one from the clean model before it goes to the output head.
            if i == 0:
                final_hidden_state = h_k_clean
            else:
                final_hidden_state = hidden_states

            # Get the next state prediction from the (potentially patched) hidden state
            next_state_seq_norm, _ = target_model.output_head(final_hidden_state)
            next_state_norm = next_state_seq_norm[:, -1, :]
            
            generated_traj_norm.append(next_state_norm)

    # --- Analyze the result ---
    # Un-normalize the final patched trajectory
    model_rollout_normalized = torch.stack(generated_traj_norm).permute(1, 0, 2).squeeze(0)
    model_rollout = (model_rollout_normalized.cpu() * target_std.cpu()) + target_mean.cpu()
    implicit_g = fit_implicit_g(model_rollout.numpy()[context_k:])
    
    print(f"Activation Patching Complete.")
    print(f"Original OOD g-value was: {ood_g_val}")
    print(f"Implicit g from patched rollout: {implicit_g:.4f}")

# --- Main Evaluation Function ---

def main():
    parser = argparse.ArgumentParser(description="Evaluate trained models.")
    parser.add_argument('--analysis', type=str, choices=['implicit_g', 'probe', 'patching'], help="Type of analysis to run.")
    parser.add_argument('--model_path', type=str, required=True, help="Path to the trained model checkpoint.")
    parser.add_argument('--test_data_path', type=str, default='data/TestSet-OOD-Spectrum.pt')
    parser.add_argument('--in_dist_data_path', type=str, default=None, help="Path to in-distribution data to include in the plot.")
    parser.add_argument('--context_k', type=int, default=10)
    # Additional args for patching
    parser.add_argument('--source_model_path', type=str, help="Path to source model for activation patching (e.g., TFN-Clean).")
    args = parser.parse_args()

    # --- FIX: More robust model type and param inference from path ---
    filename = os.path.basename(args.model_path)
    filename_no_ext = os.path.splitext(filename)[0]
    parts = filename_no_ext.split('_')

    model_type_str = parts[0]
    if model_type_str == 'tfn' and len(parts) > 1 and parts[1] == 'aux':
        model_type = 'tfn_aux'
    else:
        model_type = model_type_str
    
    # Find d_model and num_layers by looking for the 'd' and 'l' prefixes
    try:
        d_model_part = [p for p in parts if p.startswith('d')][0]
        num_layers_part = [p for p in parts if p.startswith('l')][0]
        d_model = int(d_model_part[1:])
        num_layers = int(num_layers_part[1:])
    except IndexError:
        raise ValueError(f"Could not parse d_model or num_layers from filename: {filename}")
    
    # --- Load Model ---
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    norm_stats = None
    if model_type == 'tfn':
        model = TFN(d_model=d_model, num_layers=num_layers)
    elif model_type == 'tfn_aux':
        model = TFN_Aux(d_model=d_model, num_layers=num_layers)
    elif model_type == 'gnn':
        model = GNN(hidden_dim=d_model)
        # Load normalization stats for GNN
        stats_path = 'data/gnn_norm_stats.pt'
        if os.path.exists(stats_path):
            norm_stats = torch.load(stats_path, map_location=device)
            print("Loaded GNN normalization stats.")
        else:
            print("Warning: GNN normalization stats not found. Assuming un-normalized output.")
    elif model_type == 'tfn_slot':
         model = TFN_Slot(d_model=d_model, num_layers=num_layers, slot_dim=d_model//2)
    else:
        raise ValueError("Cannot infer model type from filename.")

    # --- Run Evaluation ---
    if args.analysis == 'implicit_g':
        # Load the primary (OOD) test data
        test_data = torch.load(args.test_data_path)

        # Convert tensors to Python lists for easier manipulation
        trajectories_list = [t for t in test_data['trajectories']]
        g_values_list = test_data['g_values'].tolist()
        
        # If in-distribution data is provided, load and combine it
        if args.in_dist_data_path:
            print(f"Loading in-distribution data from {args.in_dist_data_path}...")
            in_dist_data = torch.load(args.in_dist_data_path)
            
            # Sample a few g values from the in-distribution set to plot
            in_dist_g_tensor = in_dist_data['g_values']
            # Let's pick 3 representative g-values from the training range [9.0, 10.0]
            g_samples = torch.linspace(9.1, 9.9, 3) 
            
            for g_val in g_samples:
                # Find the index of the trajectory with the closest g-value
                idx = torch.argmin(torch.abs(in_dist_g_tensor - g_val))
                
                # Append the sampled trajectory and g-value to our lists
                trajectories_list.append(in_dist_data['trajectories'][idx])
                g_values_list.append(in_dist_g_tensor[idx].item())
            
            print(f"Added {len(g_samples)} in-distribution samples to the plot.")

        # Re-assemble the test_data dictionary with the combined data
        # The plotting function expects 'g_values' to be a tensor for torch.unique
        test_data['trajectories'] = trajectories_list
        test_data['g_values'] = torch.tensor(g_values_list)

        plot_title = f"Implicit g vs Actual g - {filename}"
        generate_implicit_g_plot(model, args.model_path, test_data, args.context_k, plot_title, norm_stats)
    
    elif args.analysis == 'probe':
        if model_type != 'tfn_aux':
            raise ValueError("Linear probe analysis can only be run on a tfn-aux model.")
        run_linear_probe(args.model_path, args.test_data_path, d_model, num_layers)

    elif args.analysis == 'patching':
        if not args.source_model_path:
            raise ValueError("Activation patching requires a --source_model_path.")
        run_activation_patching(args.model_path, args.source_model_path, args.test_data_path, d_model, num_layers, args.context_k)


if __name__ == '__main__':
    main()
