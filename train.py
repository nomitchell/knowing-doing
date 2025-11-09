import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset, random_split
import argparse
import os
import time
from tqdm import tqdm
import numpy as np
from torch.optim.lr_scheduler import CosineAnnealingLR
import optuna


from models import TFN, TFN_Aux, GNN, TFN_Slot

def get_model(args, device):
    if args.model == 'tfn':
        model = TFN(d_model=args.d_model, nhead=args.nhead, num_layers=args.num_layers).to(device)
    elif args.model == 'tfn_aux':
        model = TFN_Aux(d_model=args.d_model, nhead=args.nhead, num_layers=args.num_layers).to(device)
    elif args.model == 'gnn':
        model = GNN(hidden_dim=args.d_model).to(device)
    elif args.model == 'tfn_slot':
        model = TFN_Slot(d_model=args.d_model, nhead=args.nhead, num_layers=args.num_layers, slot_dim=args.d_model//2).to(device)
    else:
        raise ValueError(f"Unknown model type: {args.model}")
    return model

def prepare_data(trajectories, g_values, batch_size, context_len):
    # All models predict the next state based on a context
    inputs = []
    targets = [] # This will now be a single state, not a sequence
    g_targets = [] # We'll need to align g-values with the new samples
    
    for i, traj in enumerate(trajectories):
        for j in range(len(traj) - context_len):
            inputs.append(traj[j:j+context_len])
            targets.append(traj[j+context_len]) # Target is the SINGLE next state
            g_targets.append(g_values[i]) # Store the corresponding g-value
    
    inputs_tensor = torch.stack(inputs)
    targets_tensor = torch.stack(targets)
    g_targets_tensor = torch.tensor(g_targets)

    # --- Normalize the data ---
    # Flatten to compute statistics across all samples and time steps
    flat_inputs = inputs_tensor.view(-1, inputs_tensor.shape[-1])
    mean = flat_inputs.mean(dim=0)
    std = flat_inputs.std(dim=0)
    std[std == 0] = 1.0 # Avoid division by zero

    inputs_tensor = (inputs_tensor - mean) / std
    # Note: We now normalize the single target state, not a sequence
    targets_tensor = (targets_tensor - mean) / std
    
    dataset = TensorDataset(inputs_tensor, targets_tensor, g_targets_tensor)
    
    train_size = int(0.9 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    
    return train_loader, val_loader, mean, std

def prepare_gnn_data(trajectories, batch_size, context_len):
    # GNN predicts acceleration from the current state
    inputs = []
    targets = [] # Target is acceleration
    dt = 1/60.0

    for traj in trajectories:
        # Calculate acceleration: a = (v_t+1 - v_t) / dt
        velocities = traj[:, 2:4]
        velocities_next = traj[1:, 2:4]
        accel1 = (velocities_next - velocities[:-1]) / dt

        velocities2 = traj[:, 6:8]
        velocities_next2 = traj[1:, 6:8]
        accel2 = (velocities_next2 - velocities2[:-1]) / dt
        
        accels = torch.cat([accel1, accel2], dim=1)

        for i in range(len(traj) - context_len -1):
             inputs.append(traj[i:i+context_len])
             targets.append(accels[i+context_len-1])

    all_targets = torch.stack(targets)
    # --- ADD THIS ---
    # Calculate mean and std dev for normalization
    mean = all_targets.mean(dim=0)
    std = all_targets.std(dim=0)
    # Save these values so you can 'un-normalize' during evaluation
    torch.save({'mean': mean, 'std': std}, 'data/gnn_norm_stats.pt')
    # --- END ADD ---

    # Normalize the targets before creating the dataset
    normalized_targets = (all_targets - mean) / std
    dataset = TensorDataset(torch.stack(inputs), normalized_targets)

    train_size = int(0.9 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    return train_loader, val_loader


def run_training(args, trial=None):
    """The main training logic, refactored to be callable."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # --- Data Loading ---
    data = torch.load(args.dataset_path)
    trajectories = data['trajectories']
    g_values = data.get('g_values') # g_values might not exist for all datasets, but needed for tfn_aux
    
    # We will store normalization stats here
    norm_stats = {}

    if args.model == 'gnn':
        train_loader, val_loader = prepare_gnn_data(trajectories, args.batch_size, args.context_len)
    else:
        # Create dummy g_values if not present
        if g_values is None:
            g_values = torch.zeros(len(trajectories))
        train_loader, val_loader, mean, std = prepare_data(trajectories, g_values, args.batch_size, args.context_len)
        norm_stats['mean'] = mean
        norm_stats['std'] = std

    # --- Model, Loss, Optimizer ---
    model = get_model(args, device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.MSELoss()
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs)


    # --- Training Loop ---
    start_time = time.time()
    for epoch in range(args.epochs):
        model.train()
        total_loss = 0
        for batch in tqdm(train_loader, desc=f"Epoch {epoch+1}/{args.epochs}"):
            optimizer.zero_grad()
            
            if args.model == 'gnn':
                inputs, targets = [b.to(device) for b in batch]
                preds = model(inputs)
                loss = criterion(preds, targets)
            elif args.model == 'tfn_aux':
                inputs, targets, g_true = [b.to(device) for b in batch]
                # The model outputs a sequence, but we only care about the last one
                state_preds_seq, g_preds = model(inputs)
                state_preds = state_preds_seq[:, -1, :] # <- Get the final prediction
                loss_mse = criterion(state_preds, targets)
                loss_probe = criterion(g_preds.squeeze(), g_true.float())
                loss = loss_mse + 0.5 * loss_probe
            else: # tfn, tfn_slot
                inputs, targets, _ = [b.to(device) for b in batch]
                # The model outputs a sequence, but the target is a single state
                preds_seq = model(inputs)
                preds = preds_seq[:, -1, :] # <- Get the final prediction
                loss = criterion(preds, targets)

            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        
        avg_train_loss = total_loss / len(train_loader)
        print(f"Epoch {epoch+1}, Avg Train Loss: {avg_train_loss:.6f}")

        scheduler.step()

        # --- Validation ---
        model.eval()
        total_val_loss = 0
        with torch.no_grad():
            for batch in val_loader:
                if args.model == 'gnn':
                    inputs, targets = [b.to(device) for b in batch]
                    preds = model(inputs)
                    loss = criterion(preds, targets)
                elif args.model == 'tfn_aux':
                    inputs, targets, g_true = [b.to(device) for b in batch]
                    state_preds_seq, g_preds = model(inputs)
                    state_preds = state_preds_seq[:, -1, :] # <- Get the final prediction
                    loss_mse = criterion(state_preds, targets)
                    loss_probe = criterion(g_preds.squeeze(), g_true.float())
                    loss = loss_mse + 0.5 * loss_probe
                else:
                    inputs, targets, _ = [b.to(device) for b in batch]
                    preds_seq = model(inputs)
                    preds = preds_seq[:, -1, :] # <- Get the final prediction
                    loss = criterion(preds, targets)
                total_val_loss += loss.item()
        
        avg_val_loss = total_val_loss / len(val_loader)
        print(f"Epoch {epoch+1}, Avg Validation Loss: {avg_val_loss:.6f}")

        # --- Optuna Pruning ---
        if trial:
            trial.report(avg_val_loss, epoch)
            if trial.should_prune():
                raise optuna.exceptions.TrialPruned()

    end_time = time.time()
    print(f"\nTraining finished. Total time: {(end_time - start_time)/60:.2f} minutes.")

    # --- Save Model ---
    # Only save if it's not an Optuna trial, or if it's the best trial (handled in optuna script)
    if not trial:
        os.makedirs('checkpoints', exist_ok=True)
        dataset_name = os.path.splitext(os.path.basename(args.dataset_path))[0]
        model_name = f"{args.model}_{dataset_name}_d{args.d_model}_l{args.num_layers}_lr{args.lr}.pt"
        save_path = os.path.join('checkpoints', model_name)
        
        # Save model state and normalization stats together
        torch.save({
            'model_state_dict': model.state_dict(),
            'norm_stats': norm_stats
        }, save_path)
        print(f"Model saved to {save_path}")
        
    return avg_val_loss


def main():
    parser = argparse.ArgumentParser(description="Train physics prediction models.")
    parser.add_argument('--model', type=str, required=True, choices=['tfn', 'tfn_aux', 'gnn', 'tfn_slot'])
    parser.add_argument('--dataset_path', type=str, required=True)
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--batch_size', type=int, default=256)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--context_len', type=int, default=10, help='Number of past frames to use as context.')
    # Model specific hyperparameters
    parser.add_argument('--d_model', type=int, default=256)
    parser.add_argument('--nhead', type=int, default=8)
    parser.add_argument('--num_layers', type=int, default=3)
    args = parser.parse_args()

    run_training(args)


if __name__ == '__main__':
    main()
