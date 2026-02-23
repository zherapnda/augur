import pandas as pd
import numpy as np
from pathlib import Path

print("=" * 80)
print("DIAGNOSTIC: Check Label Distribution")
print("=" * 80)

# Use absolute path based on script location
script_dir = Path(__file__).parent
df = pd.read_csv(script_dir.parent / "Wikelski_Data" / "unified_deseasonal.csv")

print(f"\nTotal observations: {len(df)}")
print(f"  True (pre-EQ):  {(df['has_earthquake_next_24h']==True).sum()}")
print(f"  False (normal): {(df['has_earthquake_next_24h']==False).sum()}")

true_pct = 100 * (df['has_earthquake_next_24h']==True).sum() / len(df)
print(f"\nPercentage pre-EQ: {true_pct:.1f}%")

if true_pct > 90:
    print("\n⚠️  PROBLEM: Almost all pre-EQ!")
elif true_pct > 50:
    print("\n⚠️  Imbalanced (but fixable)")
else:
    print("\n✓ Looks OK")

# Test sequence-level labeling
sequence_length = 12
seq_labels = []
for i in range(len(df) - sequence_length + 1):
    has_preq = df['has_earthquake_next_24h'].iloc[i:i+sequence_length].any()
    seq_labels.append(has_preq)

seq_labels = np.array(seq_labels)
normal_count = (~seq_labels).sum()
preq_count = seq_labels.sum()

print(f"\nWith sequence-level labeling:")
print(f"  Normal sequences: {normal_count}")
print(f"  Pre-EQ sequences: {preq_count}")
