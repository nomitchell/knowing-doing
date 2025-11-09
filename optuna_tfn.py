import optuna
from argparse import Namespace
import train

def objective(trial):
    """Define the objective function for Optuna."""
    
    # --- 1. Define the search space ---
    lr = trial.suggest_float("lr", 1e-6, 1e-3, log=True)
    d_model = trial.suggest_categorical("d_model", [128, 256, 512, 1024])
    num_layers = trial.suggest_int("num_layers", 2, 8)
    nhead = trial.suggest_categorical("nhead", [4, 8, 16]) # Transformer specific

    # --- 2. Set up arguments for the training script ---
    args = Namespace(
        model='tfn',
        dataset_path='data/TrainingSet-Noisy.pt',
        epochs=20,  # Use a fraction of total epochs for HPO
        batch_size=256,
        context_len=10,
        lr=lr,
        d_model=d_model,
        nhead=nhead,
        num_layers=num_layers
    )
    
    print(f"\n--- Starting Trial {trial.number} ---")
    print(f"Params: {trial.params}")
    
    # --- 3. Run the training and return the final validation loss ---
    try:
        final_val_loss = train.run_training(args, trial)
        return final_val_loss
    except Exception as e:
        print(f"Trial {trial.number} failed with error: {e}")
        # Return a high loss value if the trial fails for any reason
        return float('inf')

def main():
    # --- 4. Create and run the Optuna study ---
    study = optuna.create_study(
        direction="minimize",
        pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=5)
    )
    
    study.optimize(objective, n_trials=100)
    
    # --- 5. Print and save the results ---
    print("\n--- HPO Study Complete ---")
    print(f"Number of finished trials: {len(study.trials)}")
    
    best_trial = study.best_trial
    print("Best trial:")
    print(f"  Value (Validation Loss): {best_trial.value}")
    print("  Params: ")
    for key, value in best_trial.params.items():
        print(f"    {key}: {value}")

if __name__ == '__main__':
    main()
