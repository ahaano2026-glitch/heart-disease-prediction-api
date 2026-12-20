
import pandas as pd

# Load the dataset
df = pd.read_csv("heart.csv")

# Display first five records
print("\nFirst 5 Records:")
print(df.head())

# Dataset dimensions
print("\nDataset Shape:")
print(df.shape)

# Column names
print("\nColumn Names:")
print(df.columns.tolist())

# Dataset information
print("\nDataset Information:")
df.info()

# Check missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Statistical summary
print("\nStatistical Summary:")
print(df.describe())

# Target distribution
print("\nTarget Distribution:")
print(df["target"].value_counts())
