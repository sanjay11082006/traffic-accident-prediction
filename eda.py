import pandas as pd

# Load your cleaned CSV
df = pd.read_csv("cleaned_accidents.csv")

# Check exact column names
print(df.columns)
import matplotlib.pyplot as plt

# Sort states by total accidents
state_accidents = df[['State/UT/City', 'Total_Traffic_Accidents_-_Cases']].sort_values(
    by='Total_Traffic_Accidents_-_Cases', ascending=False
)

# Plot top 10 states
plt.figure(figsize=(12,6))
plt.bar(state_accidents['State/UT/City'][:10], state_accidents['Total_Traffic_Accidents_-_Cases'][:10], color='red')
plt.xticks(rotation=45)
plt.title('Top 10 States/UT by Total Traffic Accidents')
plt.ylabel('Total Accidents')
plt.show()
plt.figure(figsize=(12,6))
plt.bar(df['State/UT/City'], df['Road_Accidents_-_Cases'], label='Road Accidents')
plt.bar(df['State/UT/City'], df['Railway_Accidents_-_Cases'], bottom=df['Road_Accidents_-_Cases'], label='Railway Accidents')
plt.xticks(rotation=90)
plt.ylabel('Number of Accidents')
plt.title('Road vs Railway Accidents by State/UT')
plt.legend()
plt.show()
plt.scatter(df['Total_Traffic_Accidents_-_Injured'], df['Total_Traffic_Accidents_-_Died'])
plt.xlabel('Total Injured')
plt.ylabel('Total Died')
plt.title('Injuries vs Deaths in Traffic Accidents')
plt.show()
print(df['AccidentOccurred'].value_counts())
