# shallow_nn_regression_cbm.py
import os
import numpy as np
from pandas import read_csv
import matplotlib.pyplot as plt
import tensorflow as tf
import tensorflow.keras as tf_keras
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error
import random

# --------- User-tunable hyperparameters / training parameters ----------
DATA_PATH = "UCI-CBM-Dataset/data.txt"   
test_size = 0.2          # fraction reserved for final held-out test
val_split = 0.1          # fraction of training used for validation during each training run
h = 50                   # hidden layer size (the shallow network's single hyperparam)
n_restarts = 5          # number of random restarts (multi-start)
epochs = 12             # number of training epochs for each restart
batch_size = 100
learning_rate = 1e-3
random_seed = 42         # baseline seed (we'll vary it per restart)
# ----------------------------------------------------------------------

# Utility: set random seeds for reproducibility (for each run we'll vary seed)
def set_seed(seed):
    np.random.seed(seed)
    random.seed(seed)
    tf.random.set_seed(seed)

# Model builder (shallow: single hidden layer)
def build_shallow_model(input_dim, hidden_units, output_dim):
    model = tf_keras.Sequential(name='shallow_regressor')
    model.add(tf_keras.layers.Dense(hidden_units, activation='sigmoid', name='Layer_1',input_shape=(input_dim,)))

    # linear output (identity)
    model.add(tf_keras.layers.Dense(output_dim, activation='linear', name='Layer_2'))
    return model

# 1) Load data
if not os.path.exists(DATA_PATH):
    raise FileNotFoundError(f"Data file not found at: {DATA_PATH}\n"
                            "Make sure the path is correct and the file exists.")
data = read_csv(DATA_PATH, header=None, sep='\s+')

# 2) Prepare X and Y
X = data.iloc[:, :16].astype(float).values # Inputs → first 16 columns
Y = data.iloc[:, -2:].astype(float).values # Outputs → last 2 columns
n_samples, n_features = X.shape # X.shape returns a tuple (#_rows, #_columns)
_, n_output = Y.shape # _ means: “ignore this value” (the number of rows is not that important)
print(f"Loaded data: {n_samples} samples, {n_features} inputs, {n_output} outputs")

# 3) Train/Test split (hold-out final test set)
X_trainval, X_test, Y_trainval, Y_test = train_test_split(
    X, Y, test_size=test_size, random_state=random_seed, shuffle=True)

# 4) Scale inputs and outputs (important for regression)
# --- X normalization ---
X_min = X_trainval.min(axis=0)

X_range = X_trainval.max(axis=0) - X_min
X_range[X_range == 0] = 1  # prevent divide by zero
X_trainval_s = (X_trainval - X_min) / X_range
X_test_s = (X_test - X_min) / X_range

# --- Y normalization ---
Y_min = Y_trainval.min(axis=0)

Y_range = Y_trainval.max(axis=0) - Y_min
Y_range[Y_range == 0] = 1
Y_trainval_s = (Y_trainval - Y_min) / Y_range
Y_test_s = (Y_test - Y_min) / Y_range


# 6) Multi-start training (train several times with different random seeds)
"""
This will store the training history for each restart.

A history object usually contains:

    training loss for each epoch

    validation loss for each epoch

    other metrics"""
histories = []

"""
This stores the best validation MSE (minimum validation error) for each restart.

Example:

    restart 1 → best val MSE = 0.32

    restart 2 → best val MSE = 0.28

    restart 3 → best val MSE = 0.40"""
val_min_mse = []   # store best val mse achieved during each run


models_weights = []  # a list of lists: each sub-list contains the weights of the model at the end of that run (plus the bias)

""" A restart is retraining the model from scratch with a different random seed. (not an epoch)
    an epoch is when Training passes over the same data multiple times."""
seeds = [random_seed + i + 1 for i in range(n_restarts)] # This creates a list of random seeds for the restarts.

print(f"Starting {n_restarts} training restarts (hidden units h={h}) ...")

for i, seed in enumerate(seeds):
    set_seed(seed)
    model = build_shallow_model(n_features, h, n_output)
    model.compile(optimizer='adam', loss='mse', metrics=['mse'])
    """ history stores:

            training loss per epoch

            validation loss per epoch"""
    history = model.fit(X_trainval_s, Y_trainval_s,validation_split=val_split,epochs=epochs,batch_size=batch_size)

    histories.append(history)

    # minimal validation mse reached during this run
    val_mse_arr = history.history['val_mse']
    min_val_mse = float(np.min(val_mse_arr))
    val_min_mse.append(min_val_mse)

    # Save the model weights (not entire model) for retrieval later
    models_weights.append(model.get_weights())

    print(f"Run {i+1}/{n_restarts} seed={seed}  min_val_mse={min_val_mse:.6f}")

# 7) Select best run (lowest validation mse) and restore its weights
best_idx = int(np.argmin(val_min_mse))
worst_idx = int(np.argmax(val_min_mse))
print(f"\nBest run index: {best_idx} (seed={seeds[best_idx]})  val_mse={val_min_mse[best_idx]:.6f}")    
print(f"Worst run index: {worst_idx} (seed={seeds[worst_idx]}) val_mse={val_min_mse[worst_idx]:.6f}")

# Rebuild a fresh model and set weights to best
best_model = build_shallow_model(n_features, h, n_output)
best_model.set_weights(models_weights[best_idx])

# 8) Evaluate on the held-out test set (remember to un-scale predictions)
Y_pred_test_s = best_model.predict(X_test_s)
Y_pred_test = Y_pred_test_s * Y_range + Y_min
test_mse = mean_squared_error(Y_test, Y_pred_test)
print(f"\nTest MSE (on original target scale) of best model: {test_mse:.6f}")


# 9) Plot loss histories: overlay several runs and highlight best/worst
plt.figure(figsize=(10, 6))
num_to_plot = min(n_restarts, 8)  # avoid clutter; still include best/worst explicitly
# Choose indices to plot: include best and worst and some evenly spaced others
plot_indices = set([best_idx, worst_idx])
others = [i for i in range(n_restarts) if i not in plot_indices]
step = max(1, len(others) // max(1, (num_to_plot - len(plot_indices))))
chosen_others = others[::step][:max(0, num_to_plot - len(plot_indices))]
for idx in list(plot_indices) + chosen_others:
    hist = histories[idx]
    train_mse = hist.history.get('mse', hist.history.get('loss'))
    val_mse = hist.history.get('val_mse', hist.history.get('val_loss'))
    epochs_range = range(1, len(train_mse) + 1)

    if idx == best_idx: 
        lw = 3.0
        label = f"Run {idx} (best) seed={seeds[idx]}"
        plt.plot(epochs_range, val_mse, linewidth=lw, linestyle='-', label=label + " val")
        plt.plot(epochs_range, train_mse, linewidth=lw, linestyle='--', label=label + " train")
    elif idx == worst_idx:
        lw = 2.5
        label = f"Run {idx} (worst) seed={seeds[idx]}"
        plt.plot(epochs_range, val_mse, linewidth=lw, linestyle='-', label=label + " val")
        plt.plot(epochs_range, train_mse, linewidth=lw, linestyle='--', label=label + " train")
    else:
        lw = 1.0
        label = f"Run {idx} seed={seeds[idx]}"
        plt.plot(epochs_range, val_mse, linewidth=lw, linestyle='-', alpha=0.7, label=label + " val")
        plt.plot(epochs_range, train_mse, linewidth=lw, linestyle='--', alpha=0.6, label=label + " train")

plt.xlabel("Epoch")
plt.ylabel("MSE")
plt.title(f"Training & Validation MSE histories (h={h}) — best and worst runs highlighted")
plt.yscale('log')  # log-scale helps to visualize runs that ended in bad local minima
plt.legend(fontsize='small', bbox_to_anchor=(1.05, 1.0), loc='upper left')
plt.tight_layout()
plt.show(block=False)

# 11) Print a short summary
print("\nSummary:")
print(f" - Hidden units (h): {h}")
print(f" - Restarts: {n_restarts}")
print(f" - Epochs per run: {epochs}")
print(f" - Best validation MSE (during training): {val_min_mse[best_idx]:.6f}")
print(f" - Test MSE (original scale) for best model: {test_mse:.6f}")
plt.show()  # Keep plots open until closed by user

