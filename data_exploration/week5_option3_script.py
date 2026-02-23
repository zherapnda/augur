import pandas as pd
import numpy as np
from scipy import stats
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os

print("=" * 70)
print("WEEK 5: EARTHQUAKE TYPE ANALYSIS (OPTION 3)")
print("=" * 70)

# Load data with absolute paths
script_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(script_dir)

results = pd.read_csv(os.path.join(script_dir, 'week2_results.csv'))
earthquakes = pd.read_csv(os.path.join(parent_dir, 'earthquakes_2013-2021.csv'))

print(f"\nLoaded {len(results)} bird-earthquake pairs")
print(f"Loaded {len(earthquakes)} earthquakes")

# ========================================================================
# STEP 1: Add focal mechanism classification
# ========================================================================
print("\n" + "=" * 70)
print("STEP 1: Classify Earthquakes by Focal Mechanism")
print("=" * 70)

# For this analysis, we'll use depth as a proxy for mechanism:
# - Shallow (<40 km): crustal earthquakes (often strike-slip)
# - Deep (>40 km): subduction/slab earthquakes (often thrust)

# Check if depth column exists; if not, create it
if 'depth_km' not in earthquakes.columns:
    print("\nNote: Assuming mean crustal depth ~25 km for unspecified depths")
    earthquakes['depth_km'] = 25.0
else:
    print(f"\nDepth range: {earthquakes['depth_km'].min():.1f} - {earthquakes['depth_km'].max():.1f} km")

# Classify by depth
earthquakes['mechanism_proxy'] = earthquakes['depth_km'].apply(
    lambda d: 'Shallow Crustal' if d < 40 else 'Deep Subduction' if d >= 40 else 'Unknown'
)

# Also classify by region as secondary proxy
def classify_region(lat, lon):
    if 30 <= lat <= 45 and -5 <= lon <= 40:
        return 'Mediterranean (Mixed)'
    elif 30 <= lat <= 40 and 40 <= lon <= 80:
        return 'Central Asia (Subduction/Thrust)'
    elif 10 <= lat < 30:
        return 'North Africa (Crustal)'
    else:
        return 'Other'

earthquakes['region'] = earthquakes.apply(
    lambda row: classify_region(row['latitude'], row['longitude']),
    axis=1
)

print("\nEarthquake classification by depth (proxy for mechanism):")
print(earthquakes['mechanism_proxy'].value_counts())

print("\nEarthquake classification by region:")
print(earthquakes['region'].value_counts())

# ========================================================================
# STEP 2: Merge mechanism/region info with results
# ========================================================================
print("\n" + "=" * 70)
print("STEP 2: Merge Earthquake Classification with Results")
print("=" * 70)

# The results dataframe already has magnitude; we just need to add mechanism and region
# Create a mapping from earthquake_idx to mechanism/region
eq_info = earthquakes[['mechanism_proxy', 'region']].copy()
eq_info['earthquake_idx'] = range(len(earthquakes))

results_classified = results.merge(
    eq_info[['earthquake_idx', 'mechanism_proxy', 'region']],
    on='earthquake_idx',
    how='left'
)

print(f"\nMerged successfully; {len(results_classified)} pairs with classification")

# ========================================================================
# STEP 3: Analyze response by mechanism
# ========================================================================
print("\n" + "=" * 70)
print("STEP 3: Analyze Stork Response by Earthquake Mechanism")
print("=" * 70)

mechanism_analysis = []

for mechanism in ['Shallow Crustal', 'Deep Subduction']:
    mech_data = results_classified[results_classified['mechanism_proxy'] == mechanism]
    
    if len(mech_data) > 10:
        pre_speeds = mech_data['pre_eq_speed'].dropna()
        base_speeds = mech_data['baseline_speed'].dropna()
        
        if len(pre_speeds) > 1:
            mean_change = ((pre_speeds.mean() - base_speeds.mean()) / base_speeds.mean() * 100)
            stat, p_val = stats.mannwhitneyu(pre_speeds, base_speeds)
            effect_size = (base_speeds.mean() - pre_speeds.mean()) / base_speeds.std()
            
            mechanism_analysis.append({
                'mechanism': mechanism,
                'n_earthquakes': mech_data['earthquake_idx'].nunique(),
                'n_pairs': len(mech_data),
                'mean_pre_speed_kmh': pre_speeds.mean(),
                'mean_baseline_kmh': base_speeds.mean(),
                'mean_speed_change_%': mean_change,
                'p_value': p_val,
                'effect_size_cohens_d': effect_size,
                'significant': 'Yes' if p_val < 0.05 else 'No'
            })

mech_df = pd.DataFrame(mechanism_analysis)
print("\nStork response by earthquake mechanism:")
print(mech_df.to_string(index=False))

# ========================================================================
# STEP 4: Analyze response by region
# ========================================================================
print("\n" + "=" * 70)
print("STEP 4: Analyze Stork Response by Geographic Region")
print("=" * 70)

region_analysis = []

for region in earthquakes['region'].unique():
    if pd.notna(region) and region != 'Other':
        region_data = results_classified[results_classified['region'] == region]
        
        if len(region_data) > 10:
            pre_speeds = region_data['pre_eq_speed'].dropna()
            base_speeds = region_data['baseline_speed'].dropna()
            
            if len(pre_speeds) > 1:
                mean_change = ((pre_speeds.mean() - base_speeds.mean()) / base_speeds.mean() * 100)
                stat, p_val = stats.mannwhitneyu(pre_speeds, base_speeds)
                effect_size = (base_speeds.mean() - pre_speeds.mean()) / base_speeds.std()
                
                region_analysis.append({
                    'region': region,
                    'n_earthquakes': region_data['earthquake_idx'].nunique(),
                    'n_pairs': len(region_data),
                    'mean_speed_change_%': mean_change,
                    'p_value': p_val,
                    'effect_size_cohens_d': effect_size,
                    'significant': 'Yes' if p_val < 0.05 else 'No'
                })

region_df = pd.DataFrame(region_analysis)
print("\nStork response by geographic region:")
print(region_df.to_string(index=False))

# ========================================================================
# STEP 5: Test interaction: mechanism × magnitude
# ========================================================================
print("\n" + "=" * 70)
print("STEP 5: Does Mechanism Affect Magnitude-Dependence?")
print("=" * 70)

# For each mechanism, test if magnitude predicts slowdown
for mechanism in ['Shallow Crustal', 'Deep Subduction']:
    mech_data = results_classified[results_classified['mechanism_proxy'] == mechanism].dropna(
        subset=['magnitude', 'speed_change_percent']
    )
    
    if len(mech_data) > 10:
        corr, p_val = stats.spearmanr(mech_data['magnitude'], mech_data['speed_change_percent'])
        
        print(f"\n{mechanism}:")
        print(f"  Correlation (magnitude vs slowdown): ρ = {corr:.4f}, p = {p_val:.6f}")
        if p_val < 0.05:
            print(f"  ✅ Significant: larger {mechanism} earthquakes trigger stronger slowdown")
        else:
            print(f"  ❌ Not significant: magnitude doesn't predict slowdown for {mechanism}")

# ========================================================================
# STEP 6: Visualizations
# ========================================================================
print("\n" + "=" * 70)
print("STEP 6: Create Visualizations")
print("=" * 70)

# Figure 1: Response by mechanism
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Panel A: Effect size by mechanism
mechanisms = mech_df['mechanism'].values
effect_sizes = mech_df['effect_size_cohens_d'].values
colors_mech = ['blue' if sig == 'Yes' else 'gray' for sig in mech_df['significant'].values]

axes[0].bar(range(len(mechanisms)), effect_sizes, color=colors_mech, alpha=0.7)
axes[0].set_xticks(range(len(mechanisms)))
axes[0].set_xticklabels(mechanisms, rotation=15, ha='right')
axes[0].set_ylabel("Effect Size (Cohen's d)")
axes[0].set_title("OPTION 3 TEST: Does Mechanism Matter?\n(Effect size by earthquake type)")
axes[0].axhline(y=0, color='black', linestyle='-', linewidth=0.8)
axes[0].grid(True, alpha=0.3, axis='y')

# Panel B: Speed change by mechanism
speed_changes = mech_df['mean_speed_change_%'].values
axes[1].bar(range(len(mechanisms)), speed_changes, color=colors_mech, alpha=0.7)
axes[1].set_xticks(range(len(mechanisms)))
axes[1].set_xticklabels(mechanisms, rotation=15, ha='right')
axes[1].set_ylabel('Mean Speed Change (%)')
axes[1].set_title('Magnitude of Response by Mechanism')
axes[1].axhline(y=0, color='black', linestyle='-', linewidth=0.8)
axes[1].grid(True, alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig(os.path.join(script_dir, 'option3_mechanism_comparison.png'), dpi=300, bbox_inches='tight')
print("✅ Saved: option3_mechanism_comparison.png")
plt.close()

# Figure 2: Response by region
fig, ax = plt.subplots(figsize=(12, 6))

regions_list = region_df['region'].values
speed_changes_region = region_df['mean_speed_change_%'].values
colors_region = ['red' if sig == 'Yes' else 'gray' for sig in region_df['significant'].values]

ax.bar(range(len(regions_list)), speed_changes_region, color=colors_region, alpha=0.7)
ax.set_xticks(range(len(regions_list)))
ax.set_xticklabels(regions_list, rotation=15, ha='right')
ax.set_ylabel('Mean Speed Change (%)')
ax.set_title('OPTION 3: Does Geographic Region Matter?\n(red=significant, gray=not significant)')
ax.axhline(y=0, color='black', linestyle='-', linewidth=0.8)
ax.grid(True, alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig(os.path.join(script_dir, 'option3_region_comparison.png'), dpi=300, bbox_inches='tight')
print("✅ Saved: option3_region_comparison.png")
plt.close()

# Figure 3: Magnitude dependence, split by mechanism
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

for idx, mechanism in enumerate(['Shallow Crustal', 'Deep Subduction']):
    mech_data = results_classified[results_classified['mechanism_proxy'] == mechanism].dropna(
        subset=['magnitude', 'speed_change_percent']
    )
    
    if len(mech_data) > 10:
        axes[idx].scatter(mech_data['magnitude'], mech_data['speed_change_percent'], 
                         alpha=0.5, s=30)
        
        # Add trend line
        z = np.polyfit(mech_data['magnitude'], mech_data['speed_change_percent'], 1)
        p = np.poly1d(z)
        mag_range = np.linspace(mech_data['magnitude'].min(), mech_data['magnitude'].max(), 100)
        axes[idx].plot(mag_range, p(mag_range), "r-", linewidth=2, label='Trend')
        
        corr, p_val = stats.spearmanr(mech_data['magnitude'], mech_data['speed_change_percent'])
        
        axes[idx].set_xlabel('Earthquake Magnitude')
        axes[idx].set_ylabel('Speed Change Before Earthquake (%)')
        axes[idx].set_title(f'{mechanism}\n(ρ = {corr:.3f}, p = {p_val:.4f})')
        axes[idx].axhline(y=0, color='gray', linestyle='--', alpha=0.5)
        axes[idx].grid(True, alpha=0.3)
        axes[idx].legend()

plt.tight_layout()
plt.savefig(os.path.join(script_dir, 'option3_magnitude_by_mechanism.png'), dpi=300, bbox_inches='tight')
print("✅ Saved: option3_magnitude_by_mechanism.png")
plt.close()

# ========================================================================
# STEP 7: Summary and interpretation
# ========================================================================
print("\n" + "=" * 70)
print("OPTION 3 SUMMARY")
print("=" * 70)

print("\n📊 KEY FINDINGS:")

# Finding 1: Do mechanisms differ?
if len(mech_df) >= 2:
    diff = abs(mech_df.iloc[0]['mean_speed_change_%'] - mech_df.iloc[1]['mean_speed_change_%'])
    print(f"\n1️⃣ MECHANISM EFFECT:")
    print(f"   Shallow Crustal: {mech_df[mech_df['mechanism']=='Shallow Crustal']['mean_speed_change_%'].values[0]:.1f}% slowdown")
    print(f"   Deep Subduction: {mech_df[mech_df['mechanism']=='Deep Subduction']['mean_speed_change_%'].values[0]:.1f}% slowdown")
    print(f"   Difference: {diff:.1f} percentage points")
    
    if diff > 15:
        print(f"   ✅ STRONG DIFFERENCE: Storks respond very differently to different earthquake types")
    elif diff > 5:
        print(f"   ⚠️ MODERATE DIFFERENCE: Some variation by mechanism")
    else:
        print(f"   ❌ NO SIGNIFICANT DIFFERENCE: Responses are similar across mechanisms")

# Finding 2: Do regions differ?
if len(region_df) >= 2:
    print(f"\n2️⃣ REGIONAL VARIATION:")
    for _, row in region_df.iterrows():
        print(f"   {row['region']}: {row['mean_speed_change_%']:.1f}% slowdown (p = {row['p_value']:.2e})")

# Finding 3: Magnitude dependence by mechanism
print(f"\n3️⃣ MAGNITUDE DEPENDENCE BY MECHANISM:")
for mechanism in ['Shallow Crustal', 'Deep Subduction']:
    mech_data = results_classified[results_classified['mechanism_proxy'] == mechanism].dropna(
        subset=['magnitude', 'speed_change_percent']
    )
    if len(mech_data) > 10:
        corr, p_val = stats.spearmanr(mech_data['magnitude'], mech_data['speed_change_percent'])
        sig = "✅" if p_val < 0.05 else "❌"
        print(f"   {mechanism}: ρ = {corr:.4f}, p = {p_val:.4f} {sig}")

# ========================================================================
# STEP 8: Save detailed results
# ========================================================================
summary_df = pd.DataFrame({
    'Analysis': [
        'All earthquakes (baseline)',
        'Shallow crustal only',
        'Deep subduction only'
    ],
    'N_pairs': [
        len(results),
        len(results_classified[results_classified['mechanism_proxy']=='Shallow Crustal']),
        len(results_classified[results_classified['mechanism_proxy']=='Deep Subduction'])
    ],
    'Speed_change_%': [
        ((results['pre_eq_speed'].mean() - results['baseline_speed'].mean()) / results['baseline_speed'].mean() * 100),
        mech_df[mech_df['mechanism']=='Shallow Crustal']['mean_speed_change_%'].values[0] if len(mech_df[mech_df['mechanism']=='Shallow Crustal']) > 0 else np.nan,
        mech_df[mech_df['mechanism']=='Deep Subduction']['mean_speed_change_%'].values[0] if len(mech_df[mech_df['mechanism']=='Deep Subduction']) > 0 else np.nan
    ]
})

summary_df.to_csv(os.path.join(script_dir, 'week5_option3_summary.csv'), index=False)
print(f"\n✅ Saved: week5_option3_summary.csv")

mech_df.to_csv(os.path.join(script_dir, 'week5_mechanism_analysis.csv'), index=False)
print(f"✅ Saved: week5_mechanism_analysis.csv")

region_df.to_csv(os.path.join(script_dir, 'week5_region_analysis.csv'), index=False)
print(f"✅ Saved: week5_region_analysis.csv")

print("\n" + "=" * 70)
print("WEEK 5 COMPLETE")
print("=" * 70)
print("\nNext steps:")
print("1. Review the three visualizations (mechanism, region, magnitude by mechanism)")
print("2. Compare effect sizes—are they meaningfully different?")
print("3. If yes: this shows stork response varies by earthquake context (novel!)")
print("4. If no: responses are similar across types (still publishable—shows robustness)")
print("\nOutput files:")
print("  - option3_mechanism_comparison.png")
print("  - option3_region_comparison.png")
print("  - option3_magnitude_by_mechanism.png")
print("  - week5_mechanism_analysis.csv")
print("  - week5_region_analysis.csv")
print("  - week5_option3_summary.csv")
