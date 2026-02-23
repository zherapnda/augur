import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import os

print("=" * 70)
print("MECHANISM EFFECT WITHIN REGIONS VISUALIZATION")
print("=" * 70)

# Get script directory for saving
script_dir = os.path.dirname(os.path.abspath(__file__))

fig, ax = plt.subplots(figsize=(12, 6))

# Data
regions = ['Mediterranean', 'Central Asia', 'Central Asia']
mechanisms = ['Shallow\nOnly', 'Shallow', 'Deep']
slowdowns = [-76.8, -40.8, -36.2]
colors = ['#FF6B6B', '#FF9999', '#4ECDC4']

x_pos = [0, 2, 2.7]  # Space them so they don't overlap
bars = ax.bar(x_pos, slowdowns, width=0.6, color=colors, edgecolor='black', linewidth=1.5)

# Labels
ax.set_xticks([0, 2.35])
ax.set_xticklabels(['Mediterranean\n(Shallow Only)', 'Central Asia\n(Shallow vs Deep)'], fontsize=12)

ax.set_ylabel('Speed Slowdown (%)', fontsize=13, weight='bold')
ax.set_title('Mechanism Effect Within Regions\nGeographic Variation (39 pp) >> Mechanism Effect (4.7 pp)', 
             fontsize=14, weight='bold')

ax.axhline(y=0, color='black', linestyle='-', linewidth=0.8)
ax.grid(True, alpha=0.3, axis='y')
ax.set_ylim([-90, 5])

# Add value labels
for i, (bar, val) in enumerate(zip(bars, slowdowns)):
    ax.text(bar.get_x() + bar.get_width()/2, val-3, f'{val:.1f}%',
           ha='center', va='top', fontsize=11, weight='bold', color='white')

# Add sample size labels
ax.text(0, -82, 'n=248', ha='center', fontsize=10, style='italic')
ax.text(2.0, -82, 'n=1,055', ha='center', fontsize=10, style='italic')
ax.text(2.7, -82, 'n=1,790', ha='center', fontsize=10, style='italic')

# Add interpretation box
textstr = 'Within Central Asia: 4.7 pp difference (mechanism effect exists but is small)\nAcross regions: 39 pp difference (geography is primary driver)'
ax.text(0.5, 0.95, textstr, transform=ax.transAxes, fontsize=11,
        verticalalignment='top', bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))

plt.tight_layout()
plt.savefig(os.path.join(script_dir, 'figure_08_mechanism_within_region_FIXED.png'), dpi=300, bbox_inches='tight')
print("✅ Saved: figure_08_mechanism_within_region_FIXED.png")
plt.close()

print("=" * 70)
print("COMPLETE")
print("=" * 70)

