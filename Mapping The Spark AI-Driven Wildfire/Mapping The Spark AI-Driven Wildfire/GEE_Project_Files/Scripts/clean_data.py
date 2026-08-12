import pandas as pd

print("STARTING CLEANING V2...")

X = pd.read_csv('Inputs.txt', sep=r'\s+')

# remove bad columns
X = X.drop(columns=['SAMPLE_6', 'SAMPLE_13', 'SAMPLE_14', 'SAMPLE_15'], errors='ignore')

X.to_csv('Inputs_cleaned_v2.txt', index=False)

print("DONE ✅")
print("Final columns:", list(X.columns))