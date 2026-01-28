# =========================================================
# STEP 0: IMPORT LIBRARIES
# =========================================================
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.optim as optim

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error

import optuna

# Fix random seed for reproducibility
np.random.seed(42)
torch.manual_seed(42)

# =========================================================
# STEP 1: MULTIVARIATE DATA GENERATION
# =========================================================
T = 2000
t = np.arange(T)

# Two distinct seasonalities
season_daily = np.sin(2 * np.pi * t / 24)
season_weekly = np.sin(2 * np.pi * t / 168)

# Noise
noise_1 = np.random.normal(0, 0.4, T)
noise_2 = np.random.normal(0, 0.3, T)

# Multivariate features
feature_1 = season_daily + season_weekly + noise_1
feature_2 = 0.5 * season_daily + noise_2

data = pd.DataFrame({
    "feature_1": feature_1,
    "feature_2": feature_2
})

# =========================================================
# STEP 2: DATA VISUALIZATION
# =========================================================
plt.figure(figsize=(12,4))
plt.plot(data["feature_1"], label="Feature 1")
plt.plot(data["feature_2"], label="Feature 2")
plt.legend()
plt.title("Multivariate Time Series with Multiple Seasonalities")
plt.show()

# =========================================================
# STEP 3: DATA SCALING
# =========================================================
scaler = StandardScaler()
scaled_data = scaler.fit_transform(data)

# =========================================================
# STEP 4: SEQUENCE CREATION
# =========================================================
def create_sequences(data, seq_len):
    X, y = [], []
    for i in range(len(data) - seq_len):
        X.append(data[i:i + seq_len])
        y.append(data[i + seq_len, 0])
    return np.array(X), np.array(y)

SEQ_LEN = 48
X, y = create_sequences(scaled_data, SEQ_LEN)

# =========================================================
# STEP 5: TRAIN / TEST SPLIT (TIME-BASED)
# =========================================================
split_idx = int(0.8 * len(X))

X_train, X_test = X[:split_idx], X[split_idx:]
y_train, y_test = y[:split_idx], y[split_idx:]

X_train = torch.tensor(X_train, dtype=torch.float32)
y_train = torch.tensor(y_train, dtype=torch.float32)
X_test = torch.tensor(X_test, dtype=torch.float32)
y_test = torch.tensor(y_test, dtype=torch.float32)

# =========================================================
# STEP 6: ATTENTION-BASED LSTM MODEL
# =========================================================
class AttentionLSTM(nn.Module):
    def __init__(self, input_dim, hidden_dim):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, batch_first=True)
        self.attention = nn.Linear(hidden_dim, 1)
        self.fc = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        lstm_out, _ = self.lstm(x)
        attn_weights = torch.softmax(self.attention(lstm_out), dim=1)
        context = torch.sum(attn_weights * lstm_out, dim=1)
        output = self.fc(context)
        return output.squeeze(), attn_weights

# =========================================================
# STEP 7: HYPERPARAMETER OPTIMIZATION (OPTUNA)
# =========================================================
def objective(trial):
    hidden_dim = trial.suggest_int("hidden_dim", 32, 128)
    lr = trial.suggest_float("lr", 1e-4, 1e-2, log=True)

    model = AttentionLSTM(input_dim=2, hidden_dim=hidden_dim)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()

    for _ in range(10):
        optimizer.zero_grad()
        preds, _ = model(X_train)
        loss = criterion(preds, y_train)
        loss.backward()
        optimizer.step()

    model.eval()
    with torch.no_grad():
        preds, _ = model(X_test)

    rmse = np.sqrt(mean_squared_error(y_test.numpy(), preds.numpy()))
    return rmse

study = optuna.create_study(direction="minimize")
study.optimize(objective, n_trials=10)

best_params = study.best_params
print("Best Hyperparameters:", best_params)

# =========================================================
# STEP 8: FINAL ATTENTION MODEL TRAINING
# =========================================================
model = AttentionLSTM(input_dim=2, hidden_dim=best_params["hidden_dim"])
optimizer = optim.Adam(model.parameters(), lr=best_params["lr"])
criterion = nn.MSELoss()

EPOCHS = 20
for epoch in range(EPOCHS):
    optimizer.zero_grad()
    preds, _ = model(X_train)
    loss = criterion(preds, y_train)
    loss.backward()
    optimizer.step()
    print(f"Epoch {epoch+1}/{EPOCHS}, Loss: {loss.item():.4f}")

# =========================================================
# STEP 9: BASELINE MODEL (STANDARD LSTM)
# =========================================================
class BaselineLSTM(nn.Module):
    def __init__(self, input_dim, hidden_dim):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, batch_first=True)
        self.fc = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :]).squeeze()

baseline = BaselineLSTM(2, 64)
optimizer_b = optim.Adam(baseline.parameters(), lr=0.001)
criterion_b = nn.MSELoss()

for _ in range(20):
    optimizer_b.zero_grad()
    preds = baseline(X_train)
    loss = criterion_b(preds, y_train)
    loss.backward()
    optimizer_b.step()

# =========================================================
# STEP 10: EVALUATION METRICS
# =========================================================
def smape(y_true, y_pred):
    return np.mean(
        2 * np.abs(y_pred - y_true) /
        (np.abs(y_true) + np.abs(y_pred))
    ) * 100

def mase(y_true, y_pred, y_train):
    naive_error = np.mean(np.abs(y_train[1:] - y_train[:-1]))
    return np.mean(np.abs(y_true - y_pred)) / naive_error

model.eval()
baseline.eval()

with torch.no_grad():
    attn_preds, attn_weights = model(X_test)
    base_preds = baseline(X_test)

rmse_attn = np.sqrt(mean_squared_error(y_test.numpy(), attn_preds.numpy()))
rmse_base = np.sqrt(mean_squared_error(y_test.numpy(), base_preds.numpy()))

smape_attn = smape(y_test.numpy(), attn_preds.numpy())
smape_base = smape(y_test.numpy(), base_preds.numpy())

mase_attn = mase(y_test.numpy(), attn_preds.numpy(), y_train.numpy())
mase_base = mase(y_test.numpy(), base_preds.numpy(), y_train.numpy())

print("\nMODEL COMPARISON")
print("----------------")
print("Attention LSTM -> RMSE:", rmse_attn, "sMAPE:", smape_attn, "MASE:", mase_attn)
print("Baseline LSTM  -> RMSE:", rmse_base, "sMAPE:", smape_base, "MASE:", mase_base)

# =========================================================
# STEP 11: ATTENTION WEIGHT ANALYSIS
# =========================================================
avg_attention = attn_weights.mean(dim=0).squeeze().numpy()
important_lags = np.argsort(avg_attention)[-5:]

print("\nMost Important Time Lags (Attention):", important_lags)
