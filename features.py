import pandas as pd

# Load the cleaned CSV
df = pd.read_csv("cleaned_accidents.csv")

# Create target column
df['AccidentOccurred'] = df['Total_Traffic_Accidents_-_Cases'].apply(lambda x: 1 if x > 0 else 0)

# Additional features
df['AccidentIntensity'] = df['Total_Traffic_Accidents_-_Cases'] / df['Total_Traffic_Accidents_-_Cases'].max()
df['Road_Railway_Ratio'] = df['Road_Accidents_-_Cases'] / (df['Railway_Accidents_-_Cases'] + 1)
avg_accidents = df['Total_Traffic_Accidents_-_Cases'].mean()
df['HighAccidentState'] = df['Total_Traffic_Accidents_-_Cases'].apply(lambda x: 1 if x > avg_accidents else 0)

# Encode categorical column
df = pd.get_dummies(df, columns=['State/UT/City'], drop_first=True)

# Save final dataset
df.to_csv("final_accident_dataset.csv", index=False)
print("Feature engineering complete. Dataset saved as final_accident_dataset.csv")
