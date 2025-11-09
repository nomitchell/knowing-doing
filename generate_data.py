import os
import torch
import numpy as np
import argparse
from tqdm import tqdm
from simulator import PhysicsSimulator

def generate_dataset(simulator, num_trajectories, g_range, wind_scale_func):
    """Helper function to generate a dataset."""
    trajectories = []
    g_values = []
    for _ in tqdm(range(num_trajectories)):
        if isinstance(g_range, list): # For OOD set
             g = np.random.choice(g_range)
        else: # For training sets
             g = np.random.uniform(g_range[0], g_range[1])
        
        wind_scale = wind_scale_func(g)
        traj = simulator.run_trajectory(g, wind_scale)
        trajectories.append(torch.from_numpy(traj))
        g_values.append(g)
    return trajectories, torch.tensor(g_values, dtype=torch.float32)

def main():
    parser = argparse.ArgumentParser(description="Generate physics simulation datasets.")
    parser.add_argument('dataset', type=str, choices=['noisy', 'clean', 'correlated', 'ood'], 
                        help='The type of dataset to generate.')
    args = parser.parse_args()

    simulator = PhysicsSimulator()
    output_dir = 'data'
    os.makedirs(output_dir, exist_ok=True)

    print(f"Generating '{args.dataset}' dataset...")

    if args.dataset == 'noisy':
        trajectories, g_values = generate_dataset(
            simulator, 
            num_trajectories=10000, 
            g_range=(9.0, 10.0), 
            wind_scale_func=lambda g: 1.0
        )
        torch.save({'trajectories': trajectories, 'g_values': g_values}, os.path.join(output_dir, 'TrainingSet-Noisy.pt'))
    
    elif args.dataset == 'clean':
        trajectories, g_values = generate_dataset(
            simulator, 
            num_trajectories=10000, 
            g_range=(9.0, 10.0), 
            wind_scale_func=lambda g: 0.0
        )
        torch.save({'trajectories': trajectories, 'g_values': g_values}, os.path.join(output_dir, 'TrainingSet-Clean.pt'))

    elif args.dataset == 'correlated':
        trajectories, g_values = generate_dataset(
            simulator, 
            num_trajectories=10000, 
            g_range=(9.0, 10.0), 
            wind_scale_func=lambda g: (g / 9.5) * 1.0
        )
        torch.save({'trajectories': trajectories, 'g_values': g_values}, os.path.join(output_dir, 'TrainingSet-Correlated.pt'))

    elif args.dataset == 'ood':
        g_levels = [10.5, 11.0, 12.0, 15.0, 20.0]
        all_trajectories = []
        all_g_values = []
        for g_val in g_levels:
            print(f"Generating OOD data for g={g_val}...")
            trajectories, g_values = generate_dataset(
                simulator, 
                num_trajectories=1000, 
                g_range=[g_val],
                wind_scale_func=lambda g: 1.0
            )
            all_trajectories.extend(trajectories)
            all_g_values.extend(g_values)
        torch.save({'trajectories': all_trajectories, 'g_values': torch.tensor(all_g_values, dtype=torch.float32)}, os.path.join(output_dir, 'TestSet-OOD-Spectrum.pt'))
        
    print(f"Dataset '{args.dataset}' generated successfully.")

if __name__ == '__main__':
    main()
