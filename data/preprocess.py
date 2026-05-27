import pandas as pd

# Load the dataset from the CSV file.
# Make sure '2.csv' is in the same directory as your script, or provide the full path.
try:
    df = pd.read_csv('2Groceries_dataset1lakh.csv', encoding='latin1')
except FileNotFoundError:
    print("Error: '2.csv' not found. Please make sure the file is in the correct directory.")
    exit()

# Remove rows with any missing values.
df_cleaned = df.dropna()

# Select the first 200,000 rows of the cleaned data.
df_final = df_cleaned.head(50000)

# Save the processed data to a new CSV file without the pandas index.
df_final.to_csv('2Groceries_dataset50k.csv', index=False)

# Display the first few rows and the shape of the new dataset to confirm the changes.
print("Data after preprocessing:")
print(df_final.head())
print("\nShape of the new data (rows, columns):")
print(df_final.shape)