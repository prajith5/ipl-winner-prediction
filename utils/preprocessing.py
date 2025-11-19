import pandas as pd
from sklearn.preprocessing import LabelEncoder

# -------------------- Load Datasets --------------------
matches = pd.read_csv("C:/Users/praji/OneDrive/Desktop/pa project/data/raw/matches_updated_mens_ipl_upto_2024.csv")
deliveries = pd.read_csv("C:/Users/praji/OneDrive/Desktop/pa project/data/raw/deliveries_updated_mens_ipl_upto_2024.csv")
cricket = pd.read_csv("C:/Users/praji/OneDrive/Desktop/pa project/data/raw/Cricket_data.csv")

# -------------------- Basic Cleaning --------------------
# Remove completely empty columns
matches.dropna(axis=1, how='all', inplace=True)
deliveries.dropna(axis=1, how='all', inplace=True)
cricket.dropna(axis=1, how='all', inplace=True)

# Fill missing string values
matches[matches.select_dtypes(include='object').columns] = matches.select_dtypes(include='object').fillna("Unknown")
cricket[cricket.select_dtypes(include='object').columns] = cricket.select_dtypes(include='object').fillna("Unknown")

# Drop rows with missing essential fields in deliveries
essential_cols = ['matchId', 'inning', 'over', 'ball', 'batsman', 'bowler', 'batting_team', 'bowling_team']
deliveries.dropna(subset=essential_cols, inplace=True)

# -------------------- Feature Engineering: Matches --------------------
matches['date'] = pd.to_datetime(matches['date'])

# Convert winner columns to numeric
matches['winner_runs'] = pd.to_numeric(matches['winner_runs'], errors='coerce')
matches['winner_wickets'] = pd.to_numeric(matches['winner_wickets'], errors='coerce')

# Determine if team1 won
matches['team1_win'] = 0
matches.loc[matches['winner_runs'] > 0, 'team1_win'] = (matches['winner'] == matches['team1']).astype(int)
matches.loc[matches['winner_wickets'] > 0, 'team1_win'] = (matches['winner'] == matches['team1']).astype(int)

# Toss decision encoding
matches['toss_decision_encoded'] = matches['toss_decision'].map({'bat': 0, 'field': 1})

# Encode teams
le = LabelEncoder()
matches['team1_encoded'] = le.fit_transform(matches['team1'])
matches['team2_encoded'] = le.fit_transform(matches['team2'])

# Merge with cricket venue stats
matches = pd.merge(
    matches,
    cricket[['venue_name', 'home_runs', 'home_wickets']],
    left_on='venue',
    right_on='venue_name',
    how='left'
)

# Drop duplicate venue_name and keep only original 'venue'
matches.drop(columns=['venue_name'], inplace=True)

# -------------------- Feature Engineering: Deliveries --------------------
# Ensure total_runs is correct
deliveries['total_runs'] = deliveries['batsman_runs'] + deliveries.get('extras', 0)

# Aggregate per over
over_summary = deliveries.groupby(['matchId', 'inning', 'over']).agg({
    'total_runs': 'sum',
    'player_dismissed': 'count'
}).reset_index().rename(columns={'player_dismissed': 'wickets'})

# Add cumulative metrics
over_summary['cumulative_runs'] = over_summary.groupby(['matchId', 'inning'])['total_runs'].cumsum()
over_summary['cumulative_wickets'] = over_summary.groupby(['matchId', 'inning'])['wickets'].cumsum()

# Add match team info
over_summary = pd.merge(over_summary, matches[['matchId', 'team1', 'team2']], on='matchId', how='left')

# Get current players per over
last_ball = deliveries.groupby(['matchId', 'over']).tail(1)
current_players = last_ball[['matchId', 'over', 'batsman', 'non_striker', 'bowler']]

# -------------------- Additional Features --------------------
# Fill important string fields
matches['player_of_match'] = matches['player_of_match'].fillna("Unknown")
matches['toss_winner'] = matches['toss_winner'].fillna("Unknown")

# Venue win rate calculation
venue_win_rate = matches.groupby('venue')['team1_win'].mean().reset_index().rename(columns={'team1_win': 'venue_win_rate'})

# Merge venue win rate into matches
matches = pd.merge(matches, venue_win_rate, on='venue', how='left')

# -------------------- Save Outputs --------------------
matches.to_csv("C:/Users/praji/OneDrive/Desktop/pa project/data/preprocessed/processed_matches.csv", index=False)
deliveries.to_csv("C:/Users/praji/OneDrive/Desktop/pa project/data/preprocessed/processed_deliveries.csv", index=False)
over_summary.to_csv("C:/Users/praji/OneDrive/Desktop/pa project/data/preprocessed/over_summary.csv", index=False)
current_players.to_csv("C:/Users/praji/OneDrive/Desktop/pa project/data/preprocessed/current_players.csv", index=False)

# (Optional: Save cricket file too)
cricket.to_csv("C:/Users/praji/OneDrive/Desktop/pa project/data/preprocessed/processed_cricket.csv", index=False)

print("✅ Preprocessing completed successfully with venue column included!")
