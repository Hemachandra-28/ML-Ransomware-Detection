import pandas as pd
import glob
import os
import numpy as np

# Find ransomware CSV files
ransomware_files = glob.glob(
    "Data/Ransomware-CSVs/Ransomware/**/*.csv",
    recursive=True
)

# Find benign CSV files
benign_files = glob.glob(
    "Data/Benign-CSVs/Benign/Benign2015/**/*.csv",
    recursive=True
)

print("Ransomware files found:", len(ransomware_files))
print("Benign files found:", len(benign_files))

dataframes = []

# -----------------------------
# Read ransomware files
# -----------------------------
for file in ransomware_files:
    print("Reading ransomware:", os.path.basename(file))

    df = pd.read_csv(file)
    df.columns = df.columns.str.strip()

    # Remove duplicate columns
    df = df.loc[:, ~df.columns.duplicated()]

    df["label"] = 1

    dataframes.append(df)


# -----------------------------
# Read benign files
# -----------------------------
for file in benign_files:
    print("Reading benign:", os.path.basename(file))

    df = pd.read_csv(file)
    df.columns = df.columns.str.strip()

    # Remove duplicate columns
    df = df.loc[:, ~df.columns.duplicated()]

    df["label"] = 0

    dataframes.append(df)


# Check files
if len(dataframes) == 0:
    print("No CSV files found!")
    exit()


# -----------------------------
# Combine datasets
# -----------------------------
print("\nCombining datasets...")

data = pd.concat(dataframes, ignore_index=True)

print("Total records before cleaning:", len(data))
print("Total columns:", len(data.columns))


# -----------------------------
# Remove unnecessary columns
# -----------------------------
columns_to_remove = [
    "Flow ID",
    "Source IP",
    "Destination IP",
    "Timestamp",
    "Label"
]

for column in columns_to_remove:
    if column in data.columns:
        data.drop(columns=column, inplace=True)


# Remove duplicate columns again
data = data.loc[:, ~data.columns.duplicated()]


# -----------------------------
# Convert columns to numbers
# -----------------------------
print("\nConverting data to numeric format...")

for column in data.columns:
    if column != "label":
        data[column] = pd.to_numeric(
            data[column],
            errors="coerce"
        )


# -----------------------------
# Replace infinity values
# -----------------------------
data.replace(
    [np.inf, -np.inf],
    np.nan,
    inplace=True
)


# -----------------------------
# Remove missing values
# -----------------------------
before = len(data)

data.dropna(inplace=True)

after = len(data)

print("Rows removed because of missing values:", before - after)


# -----------------------------
# Remove duplicate rows
# -----------------------------
data.drop_duplicates(inplace=True)


# -----------------------------
# Save dataset
# -----------------------------
data.to_csv(
    "real_dataset.csv",
    index=False
)


# -----------------------------
# Results
# -----------------------------
print("\n====================================")
print("DATASET PREPARATION COMPLETED")
print("====================================")

print("Final dataset shape:", data.shape)

print("\nClass distribution:")
print(data["label"].value_counts())

print("\n0 = BENIGN")
print("1 = RANSOMWARE")

print("\nSaved as: real_dataset.csv")