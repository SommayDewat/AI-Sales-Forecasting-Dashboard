import pandas as pd

# Load Dataset
df = pd.read_csv("data/SampleSuperstore.csv", encoding="latin1")

print("\nDataset Shape:")
print(df.shape)

print("\nDataset Info:")
df.info()

print("\nMissing Values:")
print(df.isnull().sum())

print("\nDuplicate Rows:")
print(df.duplicated().sum())

print("\nSummary Statistics:")
print(df.describe())

# Convert date columns
df["Order Date"] = pd.to_datetime(df["Order Date"])
df["Ship Date"] = pd.to_datetime(df["Ship Date"])

print("\nDate Conversion Successful!")
print(df[["Order Date", "Ship Date"]].head())