import pandas as pd
import numpy as np
import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.ensemble import IsolationForest
from sklearn.svm import OneClassSVM
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

print("=" * 80)
print("WEEK 2: Four Anomaly Detection Methods")
print("=" * 80)

# Load de-seasonalized data (resolve path relative to script)
print("\nLoading de-seasonalized data...")
data_file = os.path.normpath(os.path.join(os.path.dirname(__file__), '..', 'Wikelski_Data', 'unified_deseasonal.csv'))
if not os.path.exists(data_file):
    raise FileNotFoundError(f"De-seasonalized data file not found: {data_file}")
df = pd.read_csv(data_file)
print(f"Shape: {df.shape}")

# Verify required columns
if 'activity_deseasonal' not in df.columns:
    raise KeyError("Required column 'activity_deseasonal' not found in de-seasonalized data")
if 'has_earthquake_next_24h' not in df.columns:
    raise KeyError("Required column 'has_earthquake_next_24h' not found in de-seasonalized data")

# Use de-seasonalized activity
activity = df['activity_deseasonal'].astype(float).values.reshape(-1, 1)
print(f"\nActivity shape: {activity.shape}")
print(f"Activity stats: mean={np.nanmean(activity):.4f}, std={np.nanstd(activity):.4f}")

# Create sequences (12 consecutive 15-min obs = 3 hours)
sequence_length = 12

def create_sequences(data, seq_len):
    sequences = []
    for i in range(len(data) - seq_len + 1):
        seq = data[i:i + seq_len]
        sequences.append(seq)
    return np.array(sequences)

sequences = create_sequences(activity, sequence_length)
print(f"Sequences shape: {sequences.shape}")

# Split into normal vs. pre-earthquake
# Determine normal vs pre-earthquake labels (coerce to boolean)
labels_bool = df['has_earthquake_next_24h'].astype(bool).values
normal_indices = set(np.where(labels_bool == False)[0])
preq_indices = set(np.where(labels_bool == True)[0])

normal_seqs_idx = [i for i in range(len(sequences)) if (i + sequence_length - 1) in normal_indices]
preq_seqs_idx = [i for i in range(len(sequences)) if (i + sequence_length - 1) in preq_indices]

normal_sequences = sequences[normal_seqs_idx] if len(normal_seqs_idx) > 0 else np.empty((0, sequence_length, 1))
preq_sequences = sequences[preq_seqs_idx] if len(preq_seqs_idx) > 0 else np.empty((0, sequence_length, 1))

print(f"\nNormal sequences: {normal_sequences.shape}")
print(f"Pre-earthquake sequences: {preq_sequences.shape}")

# ============================================================================
# METHOD 1: SIMPLE Z-SCORE BASELINE
# ============================================================================

print("\n" + "=" * 80)
print("METHOD 1: Simple Z-Score Baseline")
print("=" * 80)

def zscore_anomaly(data):
    if data.size == 0:
        return np.array([])
    # mean over sequence length -> ensure 1D
    mean_activity = np.mean(data, axis=1).squeeze()
    if mean_activity.ndim == 2 and mean_activity.shape[1] == 1:
        mean_activity = mean_activity.ravel()
    denom = np.std(mean_activity)
    if denom == 0:
        denom = 1e-8
    z_scores = (mean_activity - np.mean(mean_activity)) / denom
    return np.abs(np.asarray(z_scores).ravel())

zscore_normal = zscore_anomaly(normal_sequences)
zscore_preq = zscore_anomaly(preq_sequences)

print(f"Normal z-scores: mean={zscore_normal.mean():.4f}, std={zscore_normal.std():.4f}")
print(f"Pre-EQ z-scores: mean={zscore_preq.mean():.4f}, std={zscore_preq.std():.4f}")
def _pct_diff(a, b):
    # percent difference of b vs a (safe)
    if len(a) == 0 or np.mean(a) == 0:
        return np.nan
    return 100 * (np.mean(b) - np.mean(a)) / np.mean(a)

pct_diff_z = _pct_diff(zscore_normal, zscore_preq)
print(f"Difference: {pct_diff_z if not np.isnan(pct_diff_z) else 'N/A'}")

# ============================================================================
# METHOD 2: ISOLATION FOREST
# ============================================================================

print("\n" + "=" * 80)
print("METHOD 2: Isolation Forest")
print("=" * 80)

if normal_sequences.size > 0:
    X_train = normal_sequences.reshape(normal_sequences.shape[0], -1)
else:
    # create empty 2D array with correct feature dimension
    feat_dim = sequences.shape[1] * sequences.shape[2]
    X_train = np.empty((0, feat_dim))

X_all = sequences.reshape(sequences.shape[0], -1)

print(f"Training IF on {len(X_train)} normal sequences...")

if_normal = np.array([])
if_preq = np.array([])
if len(X_train) >= 5:
    if_model = IsolationForest(contamination=0.1, random_state=42, n_estimators=100)
    if_model.fit(X_train)
    if_scores_all = -if_model.score_samples(X_all)
    if_normal = if_scores_all[normal_seqs_idx]
    if_preq = if_scores_all[preq_seqs_idx]
    print(f"Normal IF scores: mean={if_normal.mean():.4f}, std={if_normal.std():.4f}")
    print(f"Pre-EQ IF scores: mean={if_preq.mean():.4f}, std={if_preq.std():.4f}")
else:
    print("Skipping IsolationForest: not enough normal sequences (need >=5)")
pct_diff_if = _pct_diff(if_normal, if_preq)
print(f"Difference: {pct_diff_if if not np.isnan(pct_diff_if) else 'N/A'}")

# ============================================================================
# METHOD 3: ONE-CLASS SVM
# ============================================================================

print("\n" + "=" * 80)
print("METHOD 3: One-Class SVM")
print("=" * 80)

print(f"Training One-Class SVM on {len(X_train)} normal sequences...")

svm_normal = np.array([])
svm_preq = np.array([])
if len(X_train) >= 10:
    svm_model = OneClassSVM(kernel='rbf', gamma='auto', nu=0.05)
    svm_model.fit(X_train)
    svm_scores_all = -svm_model.decision_function(X_all)
    svm_normal = svm_scores_all[normal_seqs_idx]
    svm_preq = svm_scores_all[preq_seqs_idx]
    print(f"Normal SVM scores: mean={svm_normal.mean():.4f}, std={svm_normal.std():.4f}")
    print(f"Pre-EQ SVM scores: mean={svm_preq.mean():.4f}, std={svm_preq.std():.4f}")
else:
    print("Skipping One-Class SVM: not enough normal sequences (need >=10)")
pct_diff_svm = _pct_diff(svm_normal, svm_preq)
print(f"Difference: {pct_diff_svm if not np.isnan(pct_diff_svm) else 'N/A'}")

# ============================================================================
# METHOD 4: ANOMALY TRANSFORMER
# ============================================================================

print("\n" + "=" * 80)
print("METHOD 4: Anomaly Transformer (Deep Learning)")
print("=" * 80)

class AnomalyTransformer(nn.Module):
    def __init__(self, input_dim=1, hidden_dim=32, num_heads=4, num_layers=2):
        super(AnomalyTransformer, self).__init__()
        self.embedding = nn.Linear(input_dim, hidden_dim)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim, nhead=num_heads, dim_feedforward=64,
            batch_first=True, activation='relu'
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.decoder = nn.Linear(hidden_dim, input_dim)
    
    def forward(self, x):
        x = self.embedding(x)
        x = self.transformer_encoder(x)
        x = self.decoder(x)
        return x

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

at_normal = np.array([])
at_preq = np.array([])
# only train transformer if there are enough normal sequences
if len(normal_sequences) >= 32:
    model = AnomalyTransformer(input_dim=1, hidden_dim=32, num_heads=4, num_layers=2).to(device)
    normal_tensor = torch.FloatTensor(normal_sequences).unsqueeze(-1).to(device)
    train_loader = DataLoader(TensorDataset(normal_tensor), batch_size=32, shuffle=True)

    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    print("Training Anomaly Transformer...")
    for epoch in range(15):
        epoch_loss = 0
        for batch_idx, (data,) in enumerate(train_loader):
            reconstructed = model(data)
            loss = criterion(reconstructed, data)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
        avg_loss = epoch_loss / len(train_loader)
        if (epoch + 1) % 5 == 0:
            print(f"  Epoch {epoch + 1}/15 - Loss: {avg_loss:.6f}")

    model.eval()
    def compute_at_scores(data):
        if len(data) == 0:
            return np.array([])
        data_tensor = torch.FloatTensor(data).unsqueeze(-1).to(device)
        with torch.no_grad():
            reconstructed = model(data_tensor)
            mse = torch.mean((data_tensor - reconstructed) ** 2, dim=(1, 2))
        return mse.cpu().numpy()

    at_normal = compute_at_scores(normal_sequences)
    at_preq = compute_at_scores(preq_sequences)
    print(f"Normal AT scores: mean={np.nanmean(at_normal):.6f}, std={np.nanstd(at_normal):.6f}")
    print(f"Pre-EQ AT scores: mean={np.nanmean(at_preq):.6f}, std={np.nanstd(at_preq):.6f}")
else:
    print("Skipping Anomaly Transformer: not enough normal sequences (need >=32)")
pct_diff_at = _pct_diff(at_normal, at_preq)
print(f"Difference: {pct_diff_at if not np.isnan(pct_diff_at) else 'N/A'}")

# ============================================================================
# COMPARISON & VISUALIZATION
# ============================================================================

print("\n" + "=" * 80)
print("RESULTS COMPARISON")
print("=" * 80)

comparison = pd.DataFrame({
    'Method': ['Z-Score', 'Isolation Forest', 'One-Class SVM', 'Anomaly Transformer'],
    'Normal_Mean': [zscore_normal.mean(), if_normal.mean(), svm_normal.mean(), at_normal.mean()],
    'Normal_Std': [zscore_normal.std(), if_normal.std(), svm_normal.std(), at_normal.std()],
    'PreEQ_Mean': [zscore_preq.mean(), if_preq.mean(), svm_preq.mean(), at_preq.mean()],
    'PreEQ_Std': [zscore_preq.std(), if_preq.std(), svm_preq.std(), at_preq.std()],
})

comparison['Pct_Difference'] = 100 * (comparison['PreEQ_Mean'] - comparison['Normal_Mean']) / comparison['Normal_Mean']

print("\n" + comparison.to_string(index=False))

# Visualize
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
methods = ['Z-Score', 'Isolation Forest', 'One-Class SVM', 'Anomaly Transformer']
normal_scores = [zscore_normal, if_normal, svm_normal, at_normal]
preq_scores = [zscore_preq, if_preq, svm_preq, at_preq]

for idx, (ax, method, normal, preq) in enumerate(zip(axes.flatten(), methods, normal_scores, preq_scores)):
    ax.hist(normal, bins=50, alpha=0.6, label='Normal', color='blue')
    ax.hist(preq, bins=50, alpha=0.6, label='Pre-EQ', color='red')
    ax.set_xlabel('Anomaly Score')
    ax.set_ylabel('Frequency')
    pct = _pct_diff(normal, preq)
    if np.isnan(pct):
        pct_label = 'N/A'
    else:
        pct_label = f'{pct:.1f}%'
    ax.set_title(f"{method}\n(Diff: {pct_label})")
    ax.legend()
    ax.grid(True, alpha=0.3)

plt.tight_layout()
out_dir = os.path.normpath(os.path.join(os.path.dirname(__file__), '..', 'data_exploration'))
os.makedirs(out_dir, exist_ok=True)
plot_path = os.path.join(out_dir, 'four_methods_comparison.png')
plt.savefig(plot_path, dpi=150)
print(f"\nOK Saved: {os.path.relpath(plot_path)}")

# Save results (pad missing arrays so lengths match)
n_normal = len(zscore_normal)
n_preq = len(zscore_preq)
def _pad_concat(a_normal, a_preq):
    an = np.asarray(a_normal).ravel()
    ap = np.asarray(a_preq).ravel()
    if an.size == 0:
        an = np.full(n_normal, np.nan)
    if ap.size == 0:
        ap = np.full(n_preq, np.nan)
    return np.concatenate([an, ap])

results_df = pd.DataFrame({
    'zscore': _pad_concat(zscore_normal, zscore_preq),
    'isolation_forest': _pad_concat(if_normal, if_preq),
    'ocsvm': _pad_concat(svm_normal, svm_preq),
    'anomaly_transformer': _pad_concat(at_normal, at_preq),
    'type': ['normal']*n_normal + ['preq']*n_preq
})

results_df.to_csv(os.path.join(out_dir, 'anomaly_scores_comparison.csv'), index=False)
print(f"OK Saved results to: {os.path.relpath(os.path.join(out_dir, 'anomaly_scores_comparison.csv'))}")

print("\n" + "=" * 80)
print("WEEK 2 COMPLETE OK")
print("=" * 80)
