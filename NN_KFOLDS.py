# shallow_nn_cv_model_selection.py

import os
import numpy as np
from pandas import read_csv
from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error
import tensorflow as tf
import tensorflow.keras as tf_keras
import random
import matplotlib.pyplot as plt
import math

# ----------------- User-tunable parameters -----------------
DATA_PATH = "UCI-CBM-Dataset/data.txt"
k_folds = 5
h_candidates = [10, 30, 50, 70]  # list of hidden units to try
n_restarts = 5
epochs = 12
batch_size = 100
learning_rate = 1e-3
random_seed = 42
val_split = 0.1
# -----------------------------------------------------------

# Utility: set random seeds for reproducibility
def set_seed(seed):
    np.random.seed(seed)
    random.seed(seed)
    tf.random.set_seed(seed)

# Shallow model builder
def build_shallow_model(input_dim, hidden_units, output_dim):
    model = tf_keras.Sequential(name='shallow_regressor')
    model.add(tf_keras.Input(shape=(input_dim,)))
    model.add(tf_keras.layers.Dense(hidden_units, name='Layer_1' , activation='sigmoid'))
    model.add(tf_keras.layers.Dense(output_dim, name='Layer_2' , activation='linear'))
    return model

# Load data
if not os.path.exists(DATA_PATH):
    raise FileNotFoundError(f"Data file not found at: {DATA_PATH}")
data = read_csv(DATA_PATH, header=None, sep='\s+')
X = data.iloc[:, :16].astype(float).values
Y = data.iloc[:, -2:].astype(float).values
n_samples, n_features = X.shape
_, n_output = Y.shape
print(f"Data: {n_samples} samples, {n_features} inputs, {n_output} outputs")

# Min-max scaling
X_min, X_max = X.min(axis=0), X.max(axis=0)
X_range = X_max - X_min
X_range[X_range == 0] = 1
X_s = (X - X_min) / X_range

Y_min, Y_max = Y.min(axis=0), Y.max(axis=0)
Y_range = Y_max - Y_min
Y_range[Y_range == 0] = 1
Y_s = (Y - Y_min) / Y_range

# ---------------- K-fold cross-validation ----------------
kf = KFold(n_splits=k_folds, shuffle=True, random_state=random_seed)

results = {}  # store statistics per h
histories_all = {}  # store histories for plotting later

for h in h_candidates:
    print(f"\nTesting hidden units h={h} ...")
    fold_best_mse = []  # best mse per fold
    
    histories_all[h] = []  # store histories for plotting
    
    for fold_idx, (train_idx, val_idx) in enumerate(kf.split(X_s)):
        X_train, X_val = X_s[train_idx], X_s[val_idx]
        Y_train, Y_val = Y_s[train_idx], Y_s[val_idx]
        
        best_val_mse_fold = np.inf # initialize the “best” validation MSE with infinity.
        best_history_fold = None 
        
        # Multi-start training
        for r in range(n_restarts):
            seed = random_seed + r + fold_idx*100
            set_seed(seed)
            
            model = build_shallow_model(n_features, h, n_output)
            model.compile(optimizer=tf_keras.optimizers.Adam(learning_rate=learning_rate),
                          loss='mse', metrics=['mse'])
            
            history = model.fit(X_train, Y_train,validation_data=(X_val, Y_val),epochs=epochs,batch_size=batch_size)
            
            # Predict validation set
            Y_val_pred = model.predict(X_val)
            val_mse = mean_squared_error(Y_val, Y_val_pred)

            
            if val_mse < best_val_mse_fold:
                best_val_mse_fold = val_mse
                best_history_fold = history
        
        # Store the best MSE for this fold
        fold_best_mse.append(best_val_mse_fold)
        histories_all[h].append(best_history_fold)
        
        print(f"  Fold {fold_idx+1}/{k_folds}: best val_mse={best_val_mse_fold:.6f}")
    
    # Compute statistics for this h
    # manual median calculation else we can use this function instead (median = np.median(fold_best_mse))
    sorted_vals = sorted(fold_best_mse)
    n = len(sorted_vals)

    if n % 2 == 1:
        # odd length → middle element
        median = sorted_vals[n // 2]
    else:
        # even length → average of the two middle elements
        median = (sorted_vals[n // 2 - 1] + sorted_vals[n // 2]) / 2

    mse_lower = np.percentile(fold_best_mse, 25)
    mse_upper = np.percentile(fold_best_mse, 75)
    spread_ratio = (mse_upper - mse_lower) / max(median, 1e-8)  # avoid divide by zero

    # Simple selection score: distance to bottom-left corner (low median, low spread)
    score = np.sqrt(median**2 + spread_ratio**2) 

    results[h] = {'score' : score,
                  'median': median, 
                  '25th': mse_lower, 
                  '75th': mse_upper, 
                  'spread_ratio': spread_ratio,
                  'all': fold_best_mse}
    
    
    print(f"h={h} summary: median={median:.6f}, 25th={mse_lower:.6f}, 75th={mse_upper:.6f}")

# ---------------- Select best h ----------------
# Best h = smallest score
best_h = min(results, key=lambda k: results[k]['score'])
print(f"\nSelected best h={best_h} based on median+spread tradeoff")

# ---------------- plot median vs spread ratio for h selection----------------

plt.figure(figsize=(7, 6))
for h, stats in results.items():
    plt.scatter(stats['median'], stats['spread_ratio'], label=f"h={h}")

plt.xlabel("Median MSE (lower is better)")
plt.ylabel("Spread ratio (lower is more stable)")
plt.title("Model Selection: Accuracy vs Stability")
plt.legend()
plt.grid(True)
plt.show()

# ----------- Plot all histories in one figure with subplots -----------
num_h = len(h_candidates)
cols = 2                                 # 2 columns of subplots
rows = math.ceil(num_h / cols)           # number of rows needed

plt.figure(figsize=(12, 4 * rows))
plt.suptitle("Training & Validation Curves for Each Hidden Unit Size (h)", fontsize=16)

for i, h in enumerate(h_candidates):
    plt.subplot(rows, cols, i + 1)
    
    histories = histories_all[h]   # all histories for this h
    
    for history in histories:
        plt.plot(history.history['loss'], color='blue', alpha=0.4)
        plt.plot(history.history['val_loss'], color='red', alpha=0.4)
    
    plt.title(f"h = {h}", fontsize=12)
    plt.xlabel("Epoch")
    plt.ylabel("MSE")
    plt.grid(True)

plt.tight_layout(rect=[0, 0, 1, 0.95])  # leave space for main title
plt.show()
