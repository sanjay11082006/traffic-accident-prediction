import pandas as pd

# Load the cleaned CSV
df = pd.read_csv("cleaned_accidents.csv")

# Create target column: HighAccidentState (1 if > average total cases, else 0)
avg_cases = df['Total_Traffic_Accidents_-_Cases'].mean()
df['HighAccidentState'] = df['Total_Traffic_Accidents_-_Cases'].apply(lambda x: 1 if x > avg_cases else 0)

# Additional features (ratios are safer than raw counts)
df['Road_Railway_Ratio'] = df['Road_Accidents_-_Cases'] / (df['Railway_Accidents_-_Cases'] + 1)
df['Injury_to_Cases_Ratio'] = df['Total_Traffic_Accidents_-_Injured'] / (df['Total_Traffic_Accidents_-_Cases'] + 1)
df['Death_to_Cases_Ratio'] = df['Total_Traffic_Accidents_-_Died'] / (df['Total_Traffic_Accidents_-_Cases'] + 1)

# DROP columns that cause data leakage (anything that directly sums up to the target)
lean_df = df.drop(columns=[
    'Total_Traffic_Accidents_-_Cases', 
    'Road_Accidents_-_Cases',
    'Railway_Accidents_-_Cases',
    'Railway_Crossing_Accidents_-_Cases',
    'Total_Traffic_Accidents_-_Injured',
    'Total_Traffic_Accidents_-_Died',
    'Road_Accidents_-_Injured',
    'Road_Accidents_-_Died',
    'Railway_Accidents_-_Injured',
    'Railway_Accidents_-_Died',
    'Railway_Crossing_Accidents_-_Injured',
    'Railway_Crossing_Accidents_-_Died',
    'Sl._No.'
], errors='ignore')

# Encode categorical column
lean_df = pd.get_dummies(lean_df, columns=['State/UT/City'], drop_first=True)

# Save final dataset
lean_df.to_csv("final_accident_dataset.csv", index=False)
print("Feature engineering complete. Dataset saved as final_accident_dataset.csv")    
