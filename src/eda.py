# src/eda.py
# Exploratory Data Analysis on UJIIndoorLoc dataset
# Goal: understand the data shape, missing values, and target distribution

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

# ── Load data ──────────────────────────────────────────────────────────────
train_df = pd.read_csv("data/trainingData.csv")
val_df   = pd.read_csv("data/validationData.csv")

print("Training shape:", train_df.shape)
print("Validation shape:", val_df.shape)

# ── Identify WAP (beacon) columns ──────────────────────────────────────────
# The dataset has 520 columns named WAP001 to WAP520 — these are RSSI values.
# The remaining columns are labels: LONGITUDE, LATITUDE, FLOOR, BUILDINGID, etc.
wap_cols = [c for c in train_df.columns if c.startswith("WAP")]
label_cols = [c for c in train_df.columns if not c.startswith("WAP")]

print(f"\nNumber of WAP (beacon) columns: {len(wap_cols)}")
print(f"Label columns: {label_cols}")

# ── Understand the "not detected" value ────────────────────────────────────
# In this dataset, 100 means a beacon was NOT detected (not an actual RSSI).
# Real RSSI values are negative (e.g., -40 to -100 dBm).
# We count how many entries are 100 to understand how sparse the data is.
total_wap_values = train_df[wap_cols].size
missing_count = (train_df[wap_cols] == 100).sum().sum()
missing_pct = missing_count / total_wap_values * 100

print(f"\nTotal WAP entries: {total_wap_values:,}")
print(f"'Not detected' entries (value=100): {missing_count:,}")
print(f"Missing RSSI percentage: {missing_pct:.2f}%")

# ── Distribution of targets ────────────────────────────────────────────────
os.makedirs("results", exist_ok=True)

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].hist(train_df["LONGITUDE"], bins=40, color="#3B8BD4", edgecolor="white")
axes[0].set_title("Longitude distribution")
axes[0].set_xlabel("Longitude")

axes[1].hist(train_df["LATITUDE"], bins=40, color="#1D9E75", edgecolor="white")
axes[1].set_title("Latitude distribution")
axes[1].set_xlabel("Latitude")

plt.tight_layout()
plt.savefig("results/target_distribution.png", dpi=150)
plt.show()
print("Saved: results/target_distribution.png")


# Spatial distribution of fingerprint samples coloured by building
plt.figure(figsize=(10, 6))

colors = ["#3B8BD4", "#1D9E75", "#D85A30"]   # one color per building

for i, building in enumerate(sorted(train_df["BUILDINGID"].unique())):
    subset = train_df[train_df["BUILDINGID"] == building]
    plt.scatter(
        subset["LONGITUDE"],
        subset["LATITUDE"],
        label=f"Building {building}",
        color=colors[i],
        alpha=0.4,
        s=5          
    )

plt.xlabel("Longitude")
plt.ylabel("Latitude")
plt.title("WiFi fingerprint sample locations by building")
plt.legend(markerscale=4)   # markerscale makes legend dots bigger so they're visible
plt.tight_layout()
plt.savefig("results/fingerprint_map.png", dpi=150)
plt.show()
print("Saved: results/fingerprint_map.png")