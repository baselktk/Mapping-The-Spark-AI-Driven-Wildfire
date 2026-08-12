import pandas as pd

X = pd.read_csv('Inputs_cleaned.txt')

print("Columns:")
print(X.columns.tolist())

print("\nSummary statistics:")
print(X.describe().T)

print("\nMissing values:")
print(X.isna().sum())