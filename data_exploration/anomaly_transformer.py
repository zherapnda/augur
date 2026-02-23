import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
import os

# ============================================================================
# PART 1: LOAD AND PREPARE DATA
# ============================================================================

print("=" * 80)
print("LOADING UNIFIED DATASET")
print("=" * 80)

# Load the unified CSV you created in Week 1
df = pd.read_csv("../Wikelski_Data/unified_animal_earthquake_data.csv")

print(f"\nDataset shape: {df.shape}")
print(f"Columns: {df.columns.tolist()}")
print(f"Date range: {df['datetime'].min()} to {df['datetime'].max()}")

# Extract ODBA column (overall dynamic body acceleration - the activity measurement)
# We'll use 'odbasum_mean' when available, else 'odba_mean'
if 'odbasum_mean' in df.columns:
    activity_col = 'odbasum_mean'
    print(f"\nUsing column: {activity_col}")
else:
    activity_col = 'odba_mean'
    print(f"\nUsing column: {activity_col}")

# Create two datasets:
# 1. Normal days (no earthquakes in next 24h) - for training
# 2. Pre-earthquake days (earthquakes in next 24h) - for testing

print("\n" + "=" * 80)
print("SPLITTING INTO NORMAL vs PRE-EARTHQUAKE")
print("=" * 80)

normal_data = df[df['has_earthquake_next_24h'] == False]
preq_data = df[df['has_earthquake_next_24h'] == True]

print(f"\nNormal days (no earthquakes): {len(normal_data)} observations")
print(f"Pre-earthquake days: {len(preq_data)} observations")

# Extract activity values
normal_activity = normal_data[activity_col].values.reshape(-1, 1)
preq_activity = preq_data[activity_col].values.reshape(-1, 1)

print(f"\nNormal activity stats:")
print(f"  Mean: {normal_activity.mean():.2f}")
print(f"  Std: {normal_activity.std():.2f}")
print(f"  Min: {normal_activity.min():.2f}")
print(f"  Max: {normal_activity.max():.2f}")

print(f"\nPre-earthquake activity stats:")
print(f"  Mean: {preq_activity.mean():.2f}")
print(f"  Std: {preq_activity.std():.2f}")
print(f"  Min: {preq_activity.min():.2f}")
print(f"  Max: {preq_activity.max():.2f}")

# Normalize data (scale to 0-1 range)
scaler = StandardScaler()
normal_activity_scaled = scaler.fit_transform(normal_activity)
preq_activity_scaled = scaler.transform(preq_activity)

# Create sequences (look at 12 consecutive 15-min observations = 3 hours)
sequence_length = 12  # 3 hours of data

def create_sequences(data, seq_len):
    """Convert 1D time series into sequences"""
    sequences = []
    for i in range(len(data) - seq_len + 1):
        seq = data[i:i + seq_len]
        sequences.append(seq)
    return np.array(sequences)

normal_sequences = create_sequences(normal_activity_scaled, sequence_length)
preq_sequences = create_sequences(preq_activity_scaled, sequence_length)

print(f"\nSequence statistics:")
print(f"  Normal sequences: {normal_sequences.shape}")
print(f"  Pre-earthquake sequences: {preq_sequences.shape}")
print(f"  Sequence length: {sequence_length} (= 3 hours)")

# ============================================================================
# PART 2: DEFINE ANOMALY DETECTION MODEL
# ============================================================================

print("\n" + "=" * 80)
print("DEFINING ANOMALY TRANSFORMER MODEL")
print("=" * 80)

class AnomalyTransformer(nn.Module):
    """
    Simplified Anomaly Transformer for 1D time series
    
    How it works:
    1. Encodes the time series into a representation
    2. Learns attention patterns (which parts matter most)
    3. Reconstructs the original signal
    4. Anomalies = big difference between input and reconstruction
    """
    
    def __init__(self, input_dim=1, hidden_dim=32, num_heads=4, num_layers=2):
        super(AnomalyTransformer, self).__init__()
        
        # Embedding layer
        self.embedding = nn.Linear(input_dim, hidden_dim)
        
        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=64,
            batch_first=True,
            activation='relu'
        )
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers
        )
        
        # Decoder (reconstruct)
        self.decoder = nn.Linear(hidden_dim, input_dim)
    
    def forward(self, x):
        """
        x: shape (batch_size, sequence_length, input_dim)
        Returns: reconstructed signal of same shape
        """
        # Embed
        x = self.embedding(x)
        
        # Encode with transformer
        x = self.transformer_encoder(x)
        
        # Decode
        x = self.decoder(x)
        
        return x

# Create model
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"\nUsing device: {device}")

model = AnomalyTransformer(input_dim=1, hidden_dim=32, num_heads=4, num_layers=2)
model = model.to(device)

print(f"Model created successfully")

# ============================================================================
# PART 3: TRAIN THE MODEL
# ============================================================================

print("\n" + "=" * 80)
print("TRAINING THE MODEL")
print("=" * 80)

# Prepare training data (only use normal days to learn "normal" behavior)
normal_sequences_tensor = torch.FloatTensor(normal_sequences).unsqueeze(-1).to(device)
# unsqueeze(-1) adds a dimension: (N, 12) -> (N, 12, 1)

# Create dataset and dataloader
train_dataset = TensorDataset(normal_sequences_tensor)
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)

# Loss function and optimizer
criterion = nn.MSELoss()  # Mean Squared Error - measures reconstruction error
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

# Training loop
num_epochs = 20
losses = []

for epoch in range(num_epochs):
    epoch_loss = 0
    
    for batch_idx, (data,) in enumerate(train_loader):
        # data shape: (batch_size, sequence_length, 1)
        
        # Forward pass
        reconstructed = model(data)
        
        # Calculate loss (how different is reconstruction from original)
        loss = criterion(reconstructed, data)
        
        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        epoch_loss += loss.item()
    
    avg_loss = epoch_loss / len(train_loader)
    losses.append(avg_loss)
    
    if (epoch + 1) % 5 == 0:
        print(f"Epoch {epoch + 1}/{num_epochs} - Loss: {avg_loss:.6f}")

print(f"\nTraining complete!")

# ============================================================================
# PART 4: COMPUTE ANOMALY SCORES
# ============================================================================

print("\n" + "=" * 80)
print("COMPUTING ANOMALY SCORES")
print("=" * 80)

model.eval()  # Set model to evaluation mode

def compute_anomaly_scores(data, model, device):
    """
    Compute anomaly score for each sequence
    Anomaly score = reconstruction error
    """
    data_tensor = torch.FloatTensor(data).unsqueeze(-1).to(device)
    
    with torch.no_grad():
        reconstructed = model(data_tensor)
        # MSE for each sequence
        mse = torch.mean((data_tensor - reconstructed) ** 2, dim=(1, 2))
    
    return mse.cpu().numpy()

normal_anomaly_scores = compute_anomaly_scores(normal_sequences, model, device)
preq_anomaly_scores = compute_anomaly_scores(preq_sequences, model, device)

print(f"\nAnomaly scores (normal days):")
print(f"  Mean: {normal_anomaly_scores.mean():.6f}")
print(f"  Std: {normal_anomaly_scores.std():.6f}")
print(f"  Min: {normal_anomaly_scores.min():.6f}")
print(f"  Max: {normal_anomaly_scores.max():.6f}")

print(f"\nAnomaly scores (pre-earthquake days):")
print(f"  Mean: {preq_anomaly_scores.mean():.6f}")
print(f"  Std: {preq_anomaly_scores.std():.6f}")
print(f"  Min: {preq_anomaly_scores.min():.6f}")
print(f"  Max: {preq_anomaly_scores.max():.6f}")

# Calculate percentage difference
pct_diff = 100 * (preq_anomaly_scores.mean() - normal_anomaly_scores.mean()) / normal_anomaly_scores.mean()
print(f"\nPre-earthquake anomaly scores are {pct_diff:.2f}% {'HIGHER' if pct_diff > 0 else 'LOWER'}")

# ============================================================================
# PART 5: VISUALIZE RESULTS
# ============================================================================

print("\n" + "=" * 80)
print("CREATING VISUALIZATIONS")
print("=" * 80)

fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# Plot 1: Training loss
axes[0, 0].plot(losses, linewidth=2)
axes[0, 0].set_xlabel('Epoch')
axes[0, 0].set_ylabel('Loss')
axes[0, 0].set_title('Training Loss Over Time')
axes[0, 0].grid(True, alpha=0.3)

# Plot 2: Anomaly scores distribution
axes[0, 1].hist(normal_anomaly_scores, bins=50, alpha=0.7, label='Normal days', color='blue')
axes[0, 1].hist(preq_anomaly_scores, bins=50, alpha=0.7, label='Pre-earthquake days', color='red')
axes[0, 1].set_xlabel('Anomaly Score')
axes[0, 1].set_ylabel('Frequency')
axes[0, 1].set_title('Distribution of Anomaly Scores')
axes[0, 1].legend()
axes[0, 1].grid(True, alpha=0.3)

# Plot 3: Box plot
data_to_plot = [normal_anomaly_scores, preq_anomaly_scores]
axes[1, 0].boxplot(data_to_plot, labels=['Normal', 'Pre-EQ'])
axes[1, 0].set_ylabel('Anomaly Score')
axes[1, 0].set_title('Anomaly Scores Comparison')
axes[1, 0].grid(True, alpha=0.3)

# Plot 4: Reconstruction example (first pre-earthquake sequence)
example_idx = 0
example_seq = preq_sequences[example_idx:example_idx+1]
example_tensor = torch.FloatTensor(example_seq).unsqueeze(-1).to(device)

with torch.no_grad():
    example_recon = model(example_tensor).cpu().numpy()

axes[1, 1].plot(example_seq[0], label='Original', marker='o', linewidth=2)
axes[1, 1].plot(example_recon[0, :, 0], label='Reconstructed', marker='s', linewidth=2, alpha=0.7)
axes[1, 1].set_xlabel('Time (15-min intervals)')
axes[1, 1].set_ylabel('Normalized Activity')
axes[1, 1].set_title('Example: Model Reconstruction of Pre-EQ Sequence')
axes[1, 1].legend()
axes[1, 1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('../data_exploration/anomaly_detection_results.png', dpi=150)
print("✓ Saved visualization to: anomaly_detection_results.png")
plt.show()

# ============================================================================
# PART 6: SAVE RESULTS
# ============================================================================

print("\n" + "=" * 80)
print("SAVING RESULTS")
print("=" * 80)

# Create results dataframe
results = {
    'data_type': ['Normal'] * len(normal_anomaly_scores) + ['Pre-EQ'] * len(preq_anomaly_scores),
    'anomaly_score': np.concatenate([normal_anomaly_scores, preq_anomaly_scores])
}

results_df = pd.DataFrame(results)
results_df.to_csv('../data_exploration/anomaly_scores.csv', index=False)

print(f"✓ Saved anomaly scores to: anomaly_scores.csv")

print("\n" + "=" * 80)
print("WEEK 2 COMPLETE ✓")
print("=" * 80)
print("\nWhat you've accomplished:")
print("✓ Trained an Anomaly Transformer model")
print("✓ Computed anomaly scores for all observations")
print("✓ Compared normal vs. pre-earthquake days")
print("✓ Created visualizations")

print("\nNext step: Week 3 - SHAP Explainability Analysis")
