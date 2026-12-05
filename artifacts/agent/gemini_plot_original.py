import os
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np

# Ensure output directory exists
output_dir = '/content/part2_outputs'
os.makedirs(output_dir, exist_ok=True)

# Configure style
sns.set_theme(style='whitegrid')
plt.rcParams.update({
    'font.size': 11,
    'axes.labelsize': 12,
    'axes.titlesize': 14,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'figure.titlesize': 16
})

# Prepare data
real_delhi_train['date'] = pd.to_datetime(real_delhi_train['date'])
climate_sorted = real_delhi_train.sort_values('date').reset_index(drop=True)

saved_paths = {}

# --- Plot 1: Geographic Scatter Plot ---
fig, ax = plt.subplots(figsize=(10, 6))
sns.scatterplot(
    data=real_airbnb,
    x='longitude',
    y='latitude',
    hue='neighbourhood_group',
    palette='Set2',
    alpha=0.6,
    edgecolor=None,
    ax=ax
)
ax.set_title('Real NYC Airbnb Listing Geographic Distribution')
ax.set_xlabel('Longitude')
ax.set_ylabel('Latitude')
ax.legend(title='Neighbourhood Group')
plt.tight_layout()
v1_path = os.path.join(output_dir, 'v1_geographic_distribution.png')
plt.savefig(v1_path, dpi=300)
plt.close()
saved_paths['v1_geographic'] = v1_path

# --- Plot 2: Room Types and Average Prices ---
fig, ax1 = plt.subplots(figsize=(8, 5))
room_stats = real_airbnb.groupby('room_type').agg(count=('id', 'count'), avg_price=('price', 'mean')).reset_index()
sns.barplot(data=room_stats, x='room_type', y='count', color='skyblue', ax=ax1)
ax1.set_ylabel('Listing Count', color='blue')
ax1.set_xlabel('Room Type')
ax1.tick_params(axis='y', labelcolor='blue')

ax2 = ax1.twinx()
sns.lineplot(data=room_stats, x='room_type', y='avg_price', color='crimson', marker='o', linewidth=2.5, ax=ax2)
ax2.set_ylabel('Average Price ($)', color='crimson')
ax2.tick_params(axis='y', labelcolor='crimson')

plt.title('Listing Count and Average Price by Airbnb Room Type')
plt.tight_layout()
v2_path = os.path.join(output_dir, 'v2_room_type_distribution.png')
plt.savefig(v2_path, dpi=300)
plt.close()
saved_paths['v2_room_type'] = v2_path

# --- Plot 3: Box plot of Airbnb Prices across Neighbourhood Groups ---
fig, ax = plt.subplots(figsize=(8, 5))
sns.boxplot(data=real_airbnb, x='neighbourhood_group', y='price', hue='neighbourhood_group', palette='Pastel1', legend=False, ax=ax)
ax.set_yscale('log')
ax.set_title('NYC Airbnb Price Spread by Neighbourhood Group (Log Scale)')
ax.set_xlabel('Neighbourhood Group')
ax.set_ylabel('Price ($)')
plt.tight_layout()
v3_path = os.path.join(output_dir, 'v3_price_spread.png')
plt.savefig(v3_path, dpi=300)
plt.close()
saved_paths['v3_price_spread'] = v3_path

# --- Plot 4: Dual-Axis Time Series of Climate Trends ---
fig, ax1 = plt.subplots(figsize=(10, 5))
sns.lineplot(data=climate_sorted, x='date', y='meantemp', color='orange', label='Temp (°C)', ax=ax1)
ax1.set_ylabel('Temperature (°C)', color='orange')
ax1.tick_params(axis='y', labelcolor='orange')

ax2 = ax1.twinx()
sns.lineplot(data=climate_sorted, x='date', y='humidity', color='teal', label='Humidity (%)', ax=ax2)
ax2.set_ylabel('Humidity (%)', color='teal')
ax2.tick_params(axis='y', labelcolor='teal')

plt.title('Daily Delhi Climate: Temperature and Humidity Over Time')
plt.tight_layout()
v4_path = os.path.join(output_dir, 'v4_climate_trends.png')
plt.savefig(v4_path, dpi=300)
plt.close()
saved_paths['v4_climate_trends'] = v4_path

# --- Plot 5: Correlation Heatmap of Climate features ---
fig, ax = plt.subplots(figsize=(6, 5))
corr_matrix = climate_sorted[['meantemp', 'humidity', 'wind_speed', 'meanpressure']].corr()
sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', fmt='.2f', vmin=-1, vmax=1, square=True, ax=ax)
ax.set_title('Correlation Matrix of Delhi Climate Features')
plt.tight_layout()
v5_path = os.path.join(output_dir, 'v5_climate_correlation.png')
plt.savefig(v5_path, dpi=300)
plt.close()
saved_paths['v5_correlation'] = v5_path

# --- Plot 6: Distribution of Climate Pressure with thresholds ---
fig, ax = plt.subplots(figsize=(8, 5))
sns.histplot(data=climate_sorted, x='meanpressure', bins=50, kde=True, color='purple', ax=ax)
ax.axvline(900, color='red', linestyle='--', linewidth=1.5, label='Min Threshold (900 hPa)')
ax.axvline(1100, color='red', linestyle='--', linewidth=1.5, label='Max Threshold (1100 hPa)')
ax.set_title('Distribution of Delhi Climate Mean Pressure with Outlier Thresholds')
ax.set_xlabel('Mean Pressure (hPa)')
ax.set_ylabel('Frequency')
ax.legend()
plt.tight_layout()
v6_path = os.path.join(output_dir, 'v6_pressure_outliers.png')
plt.savefig(v6_path, dpi=300)
plt.close()
saved_paths['v6_pressure_dist'] = v6_path

# Verify execution
for name, path in saved_paths.items():
    print(f'{name} plot saved at {path}: {os.path.exists(path)}')
