import argparse
import os
import pandas as pd
import optuna
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from datetime import datetime

# Captured once per run — all files from this run share it
RUN_TS = datetime.now().strftime("%Y%m%d_%H%M%S")

# ---------------------------------------------------------------
# ArgumentParser for command line arguments
# ---------------------------------------------------------------

args = argparse.ArgumentParser(description="Optuna NAS demo")
args.add_argument("--n-trials", type=int, default=30)
args.add_argument("--epochs", type=int, default=15000)
args.add_argument("--depth-min", type=int, default=3)
args.add_argument("--depth-max", type=int, default=5)
args.add_argument("--lr-min", type=float, default=1e-4)
args.add_argument("--lr-max", type=float, default=1e-2)
args.add_argument("--seed", type=int, default=20260908)
args.add_argument("--no-progress", action="store_true",
                help="disable Optuna progress bar")
### dataset hyperparameters ###
args.add_argument("--dataset", type=str, default="rastrigin",
                help="path to the regression dataset (CSV format)")
args.add_argument("--batch-size", type=int, default=32, help="batch size for training")
args.add_argument("--test-batch-size", type=int, default=64, help="batch size for testing")

args = args.parse_args()

torch.manual_seed(args.seed)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(args.seed)

# ---------------------------------------------------------------
# 1. Create dataloaders for training and validation
# ---------------------------------------------------------------
from regression_dataloader import get_dataloader
train_loader, test_loader = get_dataloader(
    args.dataset,
    train_batch=args.batch_size,
    test_batch=args.test_batch_size,
    normalize=False,      
    standardize=False      
)

# ---------------------------------------------------------------
# 2. Model builder (the Optuna equivalent of your NNI ModelSpace)
# ---------------------------------------------------------------
def build_model(trial, depth=3):
    layers = []
    in_features = 1
    for i in range(depth):
        out_features = trial.suggest_int(f"width_{i}", 10, 500)
        layers.append(nn.Linear(in_features, out_features))
        layers.append(nn.ReLU())
        in_features = out_features
    layers.append(nn.Linear(in_features, 1))
    return nn.Sequential(*layers)

# ---------------------------------------------------------------
# 3. Objective: build model, train briefly, return val loss
# ---------------------------------------------------------------

def objective(trial):

    device = "cuda" if torch.cuda.is_available() else "cpu"
    depth = trial.suggest_int("depth", args.depth_min, args.depth_max)
    model = build_model(trial, depth=depth).to(device)

    # lr = trial.suggest_float("lr", args.lr_min, args.lr_max, log=True)
    # optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.001, momentum=0.9)
    criterion = nn.MSELoss()

    train_curve, val_curve = [], []
    for epoch in range(args.epochs):
        # --- train ---
        model.train()
        epoch_train = 0.0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
            epoch_train += loss.item() * xb.size(0)
        epoch_train /= len(train_loader.dataset)
        train_curve.append(epoch_train)

        # --- validate ---
        model.eval()
        epoch_val = 0.0
        with torch.no_grad():
            for xb, yb in test_loader:
                xb, yb = xb.to(device), yb.to(device)
                epoch_val += criterion(model(xb), yb).item() * xb.size(0)
        epoch_val /= len(test_loader.dataset)
        val_curve.append(epoch_val)

    # Stash the curves on the trial so the callback can access them
    trial.set_user_attr("train_curve", train_curve)
    trial.set_user_attr("val_curve", val_curve)

    model_dir = os.path.join("trial_models", RUN_TS)
    os.makedirs(model_dir, exist_ok=True)
    model_path = os.path.join(model_dir, f"trial_{trial.number:04d}.pt")
    if torch.isfinite(torch.tensor(val_curve[-1])): 
        torch.save({
            "state_dict":   model.state_dict(),
            "params": trial.params,
            "trial_number": trial.number,
            "value":        val_curve[-1],
        }, model_path)

    return val_curve[-1]   # final test loss is the objective value

# ---------------------------------------------------------------
# 2. Callback: write one file per trial
# ---------------------------------------------------------------
def save_trial_losses_csv(study, trial):

    # Skip failed/pruned trials that never reached the end of objective
    if trial.state != optuna.trial.TrialState.COMPLETE:
        return
    if "train_curve" not in trial.user_attrs:
        return

    # --- Timing from Optuna's built-in timestamps ---
    duration_s = None
    if trial.datetime_start and trial.datetime_complete:
        duration_s = (trial.datetime_complete - trial.datetime_start).total_seconds()

    train_curve = trial.user_attrs["train_curve"]
    val_curve   = trial.user_attrs["val_curve"]
    n_epochs    = len(train_curve)

    # One row per epoch; metadata repeated on every row
    df = pd.DataFrame({
        "epoch":        range(n_epochs),
        "train_loss":   train_curve,
        "val_loss":     val_curve,
        "trial_number": trial.number,
        "value":        trial.value,
        "duration_s":   duration_s,
        "params":       str(trial.params),   # dict -> string for CSV
    })

    out_dir = os.path.join("trial_losses", RUN_TS)
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"trial_{trial.number:04d}.csv")
    df.to_csv(path, index=False)

    print(f"[callback] trial {trial.number}: {duration_s:.2f}s -> {path}")

# ---------------------------------------------------------------
# 3. Run study with the callback
# ---------------------------------------------------------------
if __name__ == "__main__":

    sampler = optuna.samplers.TPESampler(seed=args.seed)
    study = optuna.create_study(direction="minimize", sampler=sampler)
    study.optimize(
        objective,
        n_trials=args.n_trials,                    # also use your CLI arg
        show_progress_bar=not args.no_progress,    # also use your CLI arg
        callbacks=[save_trial_losses_csv],         # <-- THIS is what's missing
    )