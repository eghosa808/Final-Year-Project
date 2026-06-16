import os
import glob
import pandas as pd

DATA_DIR = "Data/Raw/MachineLearningCVE"
OUTPUT_FILE = "six_class_demo_test.csv"

LABEL_MAP = {
    "BENIGN": "BENIGN",
    "DoS Hulk": "DoS/DDoS",
    "DoS GoldenEye": "DoS/DDoS",
    "DoS slowloris": "DoS/DDoS",
    "DoS Slowhttptest": "DoS/DDoS",
    "DDoS": "DoS/DDoS",
    "PortScan": "PortScan",
    "FTP-Patator": "BruteForce",
    "SSH-Patator": "BruteForce",
    "Bot": "Botnet",
    "Web Attack � Brute Force": "WebAttack",
    "Web Attack � XSS": "WebAttack",
    "Web Attack � Sql Injection": "WebAttack",
    "Web Attack – Brute Force": "WebAttack",
    "Web Attack – XSS": "WebAttack",
    "Web Attack – Sql Injection": "WebAttack",
    "Web Attack \x96 Brute Force": "WebAttack",
    "Web Attack \x96 XSS": "WebAttack",
    "Web Attack \x96 Sql Injection": "WebAttack",
}

SAMPLE_SIZES = {
    "BENIGN": 1000,
    "DoS/DDoS": 1000,
    "PortScan": 1000,
    "BruteForce": 500,
    "Botnet": 200,
    "WebAttack": 200,
}

csv_files = glob.glob(os.path.join(DATA_DIR, "*.csv"))

if not csv_files:
    raise FileNotFoundError(f"No CSV files found in {DATA_DIR}")

dfs = []

for file in csv_files:
    print(f"Loading: {os.path.basename(file)}")
    temp = pd.read_csv(file, low_memory=False)
    temp.columns = temp.columns.str.strip()
    dfs.append(temp)

df = pd.concat(dfs, ignore_index=True)

print(f"\nRows before cleaning: {len(df)}")

df.replace([float("inf"), float("-inf")], pd.NA, inplace=True)
df.dropna(inplace=True)

print(f"Rows after cleaning: {len(df)}")

df["Grouped_Label"] = df["Label"].map(LABEL_MAP)
df = df[df["Grouped_Label"].notna()].copy()

demo_parts = []

for label, size in SAMPLE_SIZES.items():
    subset = df[df["Grouped_Label"] == label]

    if len(subset) == 0:
        print(f"WARNING: No records found for {label}")
        continue

    sample_count = min(size, len(subset))

    sampled = subset.sample(n=sample_count, random_state=42)
    demo_parts.append(sampled)

    print(f"{label}: selected {sample_count} records")

demo_df = pd.concat(demo_parts, ignore_index=True)
demo_df = demo_df.sample(frac=1, random_state=42).reset_index(drop=True)

# Remove helper column so your app still sees the original CICIDS2017 Label column
demo_df.drop(columns=["Grouped_Label"], inplace=True)

# Overwrite raw labels with grouped names
demo_df["Label"] = demo_df["Label"].map(LABEL_MAP)
demo_df = demo_df[demo_df["Label"].notna()].copy()

demo_df.to_csv(OUTPUT_FILE, index=False) 
print(f"\nSaved demo file as: {OUTPUT_FILE}")
print(f"Total demo rows: {len(demo_df)}")
print("\nOriginal label distribution in demo file:")
print(demo_df["Label"].value_counts())