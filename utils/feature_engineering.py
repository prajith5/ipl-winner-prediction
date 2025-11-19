import pandas as pd

# Load data
matches = pd.read_csv(
    "C:/Users/praji/OneDrive/Desktop/pa project/data/preprocessed/processed_matches.csv",
    low_memory=False  # suppress warning
)
deliveries = pd.read_csv("C:/Users/praji/OneDrive/Desktop/pa project/data/preprocessed/processed_deliveries.csv")

# Merge datasets
df = deliveries.merge(
    matches[['matchId', 'season', 'venue', 'toss_winner', 'toss_decision', 'winner']],
    on='matchId'
)

# Drop rows with essential missing values
df.dropna(subset=['batsman', 'bowler', 'batting_team', 'bowling_team', 'winner', 'venue'], inplace=True)

# Ensure inning is integer
df['inning'] = pd.to_numeric(df['inning'], errors='coerce')

# Calculate total runs
df['total_runs'] = df['batsman_runs'] + df['extras']
df['total_runs'] = pd.to_numeric(df['total_runs'], errors='coerce')

# Cumulative runs & wickets
df['cumulative_runs'] = df.groupby(['matchId', 'inning'])['total_runs'].cumsum()
df['wickets'] = df['player_dismissed'].notnull().astype(int)
df['cumulative_wickets'] = df.groupby(['matchId', 'inning'])['wickets'].cumsum()

# Overs and balls left
df['current_over'] = df['over'] + df['ball'] / 10
df['balls_left'] = 120 - ((df['over'] - 1) * 6 + df['ball'])
df['overs_left'] = df['balls_left'] / 6

# Match outcome binary label
df['match_winner'] = (df['batting_team'] == df['winner']).astype(int)

print("Unique matchId in deliveries:", deliveries['matchId'].nunique())
print("Unique matchId in matches:", matches['matchId'].nunique())

# ✅ Check if there is any 2nd inning data
if (df['inning'] == 2).sum() == 0:
    print("⚠️ No second innings data found. Skipping filtering for debugging...")
else:
    df = df[df['inning'] == 2]

# Final feature selection
feature_df = df[[ 
    'batting_team', 'bowling_team', 'batsman', 'bowler', 'venue',
    'toss_winner', 'toss_decision', 'overs_left', 'cumulative_runs',
    'cumulative_wickets', 'balls_left', 'match_winner'
]]

# Rename for clarity
feature_df = feature_df.rename(columns={
    'cumulative_runs': 'current_score',
    'cumulative_wickets': 'wickets_lost'
})

# Reset index
feature_df.reset_index(drop=True, inplace=True)

# Save to CSV
feature_df.to_csv("C:/Users/praji/OneDrive/Desktop/pa project/data/feature_matrix.csv", index=False)

print(f"✅ Feature matrix created with {len(feature_df)} rows.")
