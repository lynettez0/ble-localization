import pandas as pd 
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os 

#Load data_________________________________________________

train_df=pd.read_csv("data/TrainingData.csv")
val_df=pd.read_csv("data/ValidationData.csv")

print("Training shape:", train_df.shape)
print("Validation shape:", val_df.size)

#Identify WAP(beacons) columns____________________________________________________

wap_cols=[c for c in train_df.columns if c.startswith("WAP")]
label_cols=[c for c in train_df.columns if not c.startswith("WAP")]

print(f"\nNumber of WAP (beacons) columns: {len(wap_cols)}")
print(f"Label columns: {label_cols}")


#Understand the "not detected" value__________________________________________
#we count how many entries are 100(not detected)

total_wap_values=train_df[wap_cols].size
missing_count=(train_df[wap_cols]==100).sum().sum()
missing_percentage=missing_count/total_wap_values *100

print(f"\nTotal WAP entries: {total_wap_values:,}")
print(f"'Not Detected' entries (value=100): {missing_count:,}")
print(f"Missing RSSI percentage: {missing_percentage:.2f}%")


#Distribution of targets________________________________________________________

os.makedirs("results", exist_ok=True)

fig,axes=plt.subplots(1,2,figsize=(12,4))
axes[0].hist(train_df["LONGITUDE"],bins=40,color="#3B8BD4",edgecolor="white")
axes[0].set_title("Longitude distribution")
axes[0].set_xlabel("Longitude")

axes[1].hist(train_df["LATITUDE"],bins=40,color="#1D9E75",edgecolor="white")
axes[1].set_title("Latitude Distribution")
axes[1].set_xlabel("Latitude")

plt.tight_layout()
plt.savefig("results/target_distribution.png", dpi=1500)
plt.show()
print("Saved: result/target_distribution.png")


#spatial distribution of fingerprint samples coloured by building__________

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
        s=5          # small dot size — there are ~20k points so big dots blur together
    )

plt.xlabel("Longitude")
plt.ylabel("Latitude")
plt.title("WiFi fingerprint sample locations by building")
plt.legend(markerscale=4)   # markerscale makes legend dots bigger so they're visible
plt.tight_layout()
plt.savefig("results/fingerprint_map.png", dpi=150)
plt.show()
print("Saved: results/fingerprint_map.png")
