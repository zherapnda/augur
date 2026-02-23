import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os

print("=" * 70)
print("CONFOUND TESTS SUMMARY TABLE")
print("=" * 70)

confound_data = {
    'Test': ['Magnitude Threshold', 'Temporal CV', 'Geographic', 
             'Aftershock', 'Seasonal', 'Sample Size'],
    'Result': ['–43–62% slowdown', 'Both sig.', 'Both sig.', 
               '–34% sig.', 'All sig.', '–43–44% stable'],
    'P-value': ['<10⁻⁶', '<10⁻⁶', '<10⁻⁶', 
                '<10⁻¹⁰⁴', '<0.001', '<10⁻⁶'],
    'Status': ['✅', '✅', '✅', '✅', '✅', '✅']
}

df = pd.DataFrame(confound_data)

# Get script directory for saving
script_dir = os.path.dirname(os.path.abspath(__file__))

fig, ax = plt.subplots(figsize=(12, 4))
ax.axis('tight')
ax.axis('off')

table = ax.table(cellText=df.values, colLabels=df.columns,
                cellLoc='center', loc='center', 
                colWidths=[0.25, 0.35, 0.15, 0.1])

table.auto_set_font_size(False)
table.set_fontsize(10)
table.scale(1, 2)

# Color header
for i in range(len(df.columns)):
    table[(0, i)].set_facecolor('#4CAF50')
    table[(0, i)].set_text_props(weight='bold', color='white')

# Color all rows green (passed)
for i in range(1, len(df) + 1):
    for j in range(len(df.columns)):
        table[(i, j)].set_facecolor('#E8F5E9')

plt.title('Six Independent Confound Tests: All Passed ✅', 
          fontsize=14, weight='bold', pad=20)
plt.savefig(os.path.join(script_dir, 'figure_07_confound_summary.png'), dpi=300, bbox_inches='tight')
print("✅ Saved: figure_07_confound_summary.png")
plt.close()

print("=" * 70)
print("COMPLETE")
print("=" * 70)
