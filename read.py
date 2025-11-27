import pandas as pd

# Load the file
df = pd.read_csv("data.csv")

# Show the first few rows
df.head()
df.info()
df.describe()
df.columns = df.columns.str.strip().str.replace(' ', '_')
df.head()
df.isnull().sum()
df.to_csv("data.csv", index=False)
# Check column names and types
print(df.info())

# Check for missing values
print(df.isnull().sum())
# Remove spaces/special characters from column names
df.columns = df.columns.str.strip().str.replace(' ', '_')
print(df.columns)
df['AccidentOccurred'] = df['Total_Traffic_Accidents_-_Cases'].apply(lambda x: 1 if x > 0 else 0)
df.to_csv("cleaned_accidents.csv", index=False)







