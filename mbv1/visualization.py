import torch
import pandas as pd
import numpy as np
import os
from torch.utils.data import DataLoader, TensorDataset
import matplotlib.pyplot as plt
from model_custom import SimpleModel as Model

DATASET_NAME = 'rastrigin_1d_pi'
STANDARDIZE = True

if 'rastrigin' in DATASET_NAME:
    x_padding = 5
    y_padding = 5
elif 'xsquare' in DATASET_NAME:
    x_padding = 2
    y_padding = 2
elif 'cosine' in DATASET_NAME:
    y_padding = 0.5
    y_padding = 0.5

device = 'cuda' if torch.cuda.is_available() else 'cpu'

model_dir = "split/saved_models/custom/finetune"

### Dataset ###
"""Compare all architectures on Rastrigin without normalization."""

# import and preparing data for dataset/dataloader
df = pd.read_csv(f'data/{DATASET_NAME}.csv')
# print(f"x range: [{x.min():.3f}, {x.max():.3f}]")
# print(f"y range: [{y.min():.3f}, {y.max():.3f}]")
x, y = df['x'], df['y']
x, y = torch.tensor(x, dtype=torch.float32), torch.tensor(y, dtype=torch.float32)
x, y = x.unsqueeze(1), y.unsqueeze(1)
        
# Split data
dataset = TensorDataset(x, y)
train_size = 256
test_size = 64
_, test_dataset = torch.utils.data.random_split(dataset, [train_size, test_size], generator=torch.Generator().manual_seed(123))
test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)

x, y = [], []

for _x, _y in test_loader:
    x.extend(_x.numpy().reshape(-1,))
    y.extend(_y.numpy().reshape(-1,))
data_sorted = sorted(list(zip(x, y)), key=lambda x:x[0])



###

dataset = "rastrigin"
in_dim = 1
hid_dim = 10
out_dim = 1
total_layers = [3, 4, 5]

arch_models = {_total_layers: 
    {'total_params': [], 'cfg': [], 'test_loss': [], 'final_iteration': [], 'filepath': []} for _total_layers in total_layers}

arch_preds = {_total_layers: 
              {'preds': [], 'upper_preds': [], 'lower_preds': []} for _total_layers in total_layers}

for _total_layers in total_layers:
    print("Check for total layers:", _total_layers)
    for idx in range(10): # TODO total number of runs to look at. hardcoded is fine?
        run_idx = idx
        subdir1 = f"{dataset}_hid{_total_layers}_{hid_dim}neuron"
        subdir2 = f"run_{run_idx}"

        dir = os.path.join(model_dir, subdir1, subdir2)
        files = sorted(os.listdir(dir))

        model_ckpt = sorted([file for file in files if file.endswith(".pth.tar")],
                            key= lambda x: int(x.split("_")[-1].replace(".pth.tar", "")))
        
        model_csv = sorted([file for file in files if file.endswith(".csv")],
                            key= lambda x: int(x.split("_")[-1].replace(".csv", "")))

        last_cfg = []
        last_split_iteration = 0 # latest split iteration where split occured

        for iteration, filename in enumerate(model_ckpt):
            ckpt = torch.load(
                os.path.join(dir, filename),
                weights_only=False,
            )
            # print(f"iteration {iteration} -> {ckpt['cfg']}")
            if last_cfg == ckpt['cfg']:
                # print(f"No splitting occured.")
                pass
            else:
                if abs(iteration-last_split_iteration>1):
                    print(f"Network split again after no splitting occurence. run idx: {run_idx} at iteration: {iteration}, last iteration: {last_split_iteration}")
                last_split_iteration = iteration
            last_cfg = ckpt['cfg']

        ckpt = torch.load(os.path.join(dir, model_ckpt[last_split_iteration]), weights_only=False)
        model = Model(ckpt['cfg'], dataset="rastrigin", activation='relu')
        model.load_state_dict(ckpt['state_dict'])
        model.to(device)

        # test model
        model.eval()
        with torch.no_grad():
            for inp, targets in test_loader:
                # values = torch.stack((x, y)).sort(dim=0).values # sort for better visualization
                # x, y = values[0].to(device), values[1].to(device)
                inp, targets = inp.to(device), targets.to(device)
                preds = model(inp)
                loss = torch.nn.functional.mse_loss(preds, targets.to(device))
                # print(f"Run idx: {run_idx}, total layers: {_total_layers}, iteration: {last_split_iteration}, test loss: {loss.item():.4f}")
                arch_models[_total_layers]['test_loss'].append(loss.item())
                arch_preds[_total_layers]['preds'].append(preds.cpu().numpy())
            
        total_params = [p.numel() for p in model.parameters()]
        arch_models[_total_layers]['final_iteration'].append(last_split_iteration)
        arch_models[_total_layers]['total_params'].append(total_params)
        arch_models[_total_layers]['cfg'].append(ckpt['cfg']) 
        # df = pd.read_csv(os.path.join(dir, model_csv[last_split_iteration]))
        # arch_models[_total_layers]['perf'].append(df.iloc[-1].to_list())
    
    models_preds = arch_preds[_total_layers]['preds']
    arch_preds[_total_layers]['mean_preds'] = np.mean(models_preds, axis=0).reshape(-1,)
    arch_preds[_total_layers]['upper_preds'] = np.max(models_preds, axis=0).reshape(-1,)
    arch_preds[_total_layers]['lower_preds'] = np.min(models_preds, axis=0).reshape(-1,)
    # print(arch_preds[_total_layers]['mean_preds'])

arch_avg_loss = {_total_layers: {} for _total_layers in total_layers}

for _total_layers in total_layers:
    arch_train_loss = []
    arch_test_loss = []            

    arch_test_loss = np.vstack(arch_models[_total_layers]['test_loss'])
    
    arch_avg_loss[_total_layers]['test_loss'] = arch_test_loss.mean(axis=0)
    arch_avg_loss[_total_layers]['std_test_error'] = arch_test_loss.std(axis=0)

for _total_layers in total_layers:
    print(f"Total layers: {_total_layers}")
    for idx in range(len(arch_models[_total_layers]['test_loss'])):
        print(f"  Run idx: {idx}, test loss: {arch_models[_total_layers]['test_loss'][idx]:.4f}")

for _total_layers in total_layers:
    dct_save = {
        'test_loss': arch_models[_total_layers]['test_loss'], 
        'total_params': np.sum(arch_models[_total_layers]['total_params'], axis=1), 
        'final_iteration': arch_models[_total_layers]['final_iteration'],
        'cfg': arch_models[_total_layers]['cfg']
    }
    df = pd.DataFrame(dct_save).to_csv(f"output/{DATASET_NAME}_arch{_total_layers}_details.csv", index=False)

### combine loss for all splits
combined_loss = {_total_layers: {'train_loss': np.array([]), 'test_loss': np.array([])} for _total_layers in total_layers}
for _total_layers in total_layers:
    print("Check for total layers:", _total_layers)
    best_run = np.argmin(arch_models[_total_layers]['test_loss'])
    final_split = arch_models[_total_layers]['final_iteration'][best_run]
    for split in range(final_split):
        subdir1 = f"{dataset}_hid{_total_layers}_{hid_dim}neuron"
        subdir2 = f"run_{best_run}"
        filename = f'rastrigin_loss_log_{split}.csv'

        path = os.path.join(model_dir, subdir1, subdir2, filename)
        train_loss, test_loss = np.loadtxt(path, delimiter=',', skiprows=1, unpack=True, dtype=np.float32)
        combined_loss[_total_layers]['train_loss'] = np.append(combined_loss[_total_layers]['train_loss'], train_loss)
        combined_loss[_total_layers]['test_loss'] = np.append(combined_loss[_total_layers]['test_loss'], test_loss)




###
# ==================== VISUALIZATION ==================== #

# 1. Training curves comparison
ncols = 4
nrows = int(np.ceil(len(total_layers) / ncols))

fig, axes = plt.subplots(nrows=nrows, ncols=ncols,
                        figsize=(4*ncols, 3*nrows),
                        squeeze=False)   # always 2-D, even if 1xN or Nx1
axes = axes.flatten()

for idx, _total_layers in enumerate(total_layers):
    result = combined_loss[_total_layers]
    # total_params = arch_mean_preds[_total_layers]['total_params']

    ax = axes[idx]
    ax.plot(range(len(result['train_loss'])), result['train_loss'], label='Train', color='blue', alpha=0.7)
    ax.plot(result['test_loss'], label='Test', color='red', alpha=0.7)
    # ax.set_title(f'{name}\nTest MSE: {result["test_loss"][-1]:.4f}\nParams: {result["params"]}')
    ax.set_title(f'Layers {_total_layers}\nTest MSE: {result["test_loss"][-1]:.4f}')
    ax.set_xlabel('Epoch')
    ax.set_ylabel('MSE Loss')
    ax.legend()
    ax.grid(True, alpha=0.3)
    # ax.set_yscale('log')

plt.tight_layout()
# plt.show()

fig.savefig(f'image/{DATASET_NAME}_loss.png')

# 3. Individual predictions for all models

ncols = 4
nrows = int(np.ceil(len(total_layers) / ncols))

fig, axes = plt.subplots(nrows=nrows, ncols=ncols,
                        figsize=(4*ncols, 3*nrows),
                        squeeze=False)   # always 2-D, even if 1xN or Nx1

fig.suptitle("Mean predictions with upper/lower bounds for all architectures", fontsize=16)

for i, _total_layers in enumerate(total_layers):
    final_test_loss = arch_avg_loss[_total_layers]['test_loss'][-1]

    mu = np.array(sorted(list(zip(x, arch_preds[_total_layers]['mean_preds'])), key=lambda x:x[0])) # mean
    upper = np.array(sorted(list(zip(x, arch_preds[_total_layers]['upper_preds'])), key=lambda x:x[0])) # upper bound
    lower = np.array(sorted(list(zip(x, arch_preds[_total_layers]['lower_preds'])), key=lambda x:x[0])) # lower bound
    r, c = divmod(i, ncols)               # row, col in the grid
    ax = axes[r, c]
    
    ax.fill_between(mu[:, 0], upper[:, 1], lower[:, 1],
                    color="tab:blue", alpha=0.25, label="mean ± upper/lower bound")
    ax.plot(np.array(data_sorted)[:, 0], mu[:, 1], color="tab:blue", lw=2, label="mean prediction") # take only input from test dataset
    ax.plot(np.array(data_sorted)[:, 0], np.array(data_sorted)[:, 1], color="black", lw=2, label="ground truth")
    ax.scatter(np.array(data_sorted)[:, 0], np.array(data_sorted)[:, 1], color='red', s=10, zorder=5)

    ax.set_title(f"Layers {_total_layers} \nTest MSE: {final_test_loss:.4f}")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.grid(alpha=0.3)


# hide unused subplots when len(total_layers) isn't a multiple of ncols
for j in range(len(total_layers), nrows * ncols):
    r, c = divmod(j, ncols)
    axes[r, c].axis("off")

# one shared legend (optional)
handles, labels = axes[0, 0].get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", ncol=3)

fig.tight_layout()
# plt.show()


fig.savefig(f'image/{DATASET_NAME}_mean_preds.png')

# 3. predictions of best model for all architectures

ncols = 4
nrows = int(np.ceil(len(total_layers) / ncols))

fig, axes = plt.subplots(nrows=nrows, ncols=ncols,
                        figsize=(4*ncols, 3*nrows),
                        squeeze=False)   # always 2-D, even if 1xN or Nx1

fig.suptitle("Best model for all architectures", fontsize=16)

for i, _total_layers in enumerate(total_layers):
    best_model_idx = np.argmin(arch_models[_total_layers]['test_loss'])
    best_model_preds = arch_preds[_total_layers]['preds'][best_model_idx].reshape(-1,)
    best_model_preds = np.array(sorted(zip(x, best_model_preds), key=lambda x:x[0]))

    r, c = divmod(i, ncols)               # row, col in the grid
    ax = axes[r, c]
    
    ax.plot(np.array(data_sorted)[:, 0], best_model_preds[:, 1], color="tab:blue", lw=2, label="best model prediction") # take only input from test dataset
    ax.plot(np.array(data_sorted)[:, 0], np.array(data_sorted)[:, 1], color="black", lw=2, label="ground truth")
    ax.scatter(np.array(data_sorted)[:, 0], np.array(data_sorted)[:, 1], color='red', s=10, zorder=5)

    ax.set_title(f"Layers {_total_layers} \nTest MSE: {arch_models[_total_layers]['test_loss'][best_model_idx]:.4f}")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.grid(alpha=0.3)


# hide unused subplots when len(total_layers) isn't a multiple of ncols
for j in range(len(total_layers), nrows * ncols):
    r, c = divmod(j, ncols)
    axes[r, c].axis("off")

# one shared legend (optional)
handles, labels = axes[0, 0].get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", ncol=3)

fig.tight_layout()
# plt.show()


fig.savefig(f'image/{DATASET_NAME}_best_preds.png')