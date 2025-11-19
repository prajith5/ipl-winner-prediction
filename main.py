import pandas as pd
import numpy as np
import joblib
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score
from sklearn.utils import shuffle
import matplotlib.pyplot as plt
import seaborn as sns
from joblib import Parallel, delayed

# Load the trained Classification model
model_path = 'C:/Users/praji/OneDrive/Desktop/pa project/models/best_model.pkl'
model = joblib.load(model_path)

# Load the Clustering models
scaler = joblib.load('C:/Users/praji/OneDrive/Desktop/pa project/models/kmeans_scaler.pkl')
kmeans = joblib.load('C:/Users/praji/OneDrive/Desktop/pa project/models/kmeans_model.pkl')

# Load feature matrix to extract teams, players, bowlers, and venues
feature_df = pd.read_csv("C:/Users/praji/OneDrive/Desktop/pa project/data/feature_matrix.csv")
print(feature_df.columns)

# Prepare selection lists
teams = sorted(feature_df['batting_team'].unique())
players = sorted(feature_df['batsman'].unique())
bowlers = sorted(feature_df['bowler'].unique())
venues = sorted(feature_df['venue'].unique())

def display_list(options):
    for idx, option in enumerate(options, 1):
        print(f"{idx}. {option}")
    print()

def get_choice(options, prompt_text):
    while True:
        try:
            choice = int(input(prompt_text))
            if 1 <= choice <= len(options):
                return options[choice - 1]
            else:
                print("Invalid choice. Try again.")
        except ValueError:
            print("Please enter a number.")
def permutation_test(model, X, y, categorical_cols, num_permutations=200, n_jobs=-1):
    """ Fast permutation test with parallel processing """

    # Encode categorical columns
    le_dict = {}
    X_encoded = X.copy()
    for col in categorical_cols:
        le = LabelEncoder()
        X_encoded[col] = le.fit_transform(X_encoded[col])
        le_dict[col] = le

    # Original model performance
    original_preds = model.predict(X_encoded)
    original_accuracy = accuracy_score(y, original_preds)

    def single_permutation():
        y_permuted = shuffle(y, random_state=None)
        perm_acc = accuracy_score(y_permuted, original_preds)
        return perm_acc

    # Run permutations in parallel
    perm_accuracies = Parallel(n_jobs=n_jobs)(delayed(single_permutation)() for _ in range(num_permutations))

    # Calculate p-value
    p_value = np.mean(np.array(perm_accuracies) >= original_accuracy)

    return original_accuracy, perm_accuracies, p_value, le_dict
# Use the above permutation test within your main function
def predict_match_winner_and_cluster():
    print("🏏 Cricket Match Winner Prediction 🏏")
    print("Please enter the following match details:\n")
    
    # Get the team names first
    print("Select Team A:")
    display_list(teams)
    team_a = get_choice(teams, "Enter the number for Team A: ")

    print("\nSelect Team B:")
    display_list(teams)
    team_b = get_choice(teams, "Enter the number for Team B: ")

    # Get toss and toss decision
    print("\nSelect Toss Winner:")
    print(f"1. {team_a}")
    print(f"2. {team_b}")
    toss_choice = input("Enter 1 or 2: ").strip()
    toss_winner = team_a if toss_choice == "1" else team_b

    toss_decision = input("Enter Toss Decision (bat/field): ").strip().lower()

    # Determine the batting team based on toss decision
    if toss_decision == 'bat':
        batting_team = toss_winner
        
        bowling_team = team_a if toss_winner != team_a else team_b
    else:
        bowling_team = toss_winner
        batting_team = team_a if toss_winner != team_a else team_b

    print(f"\nBatting Team: {batting_team}")
    print(f"Bowling Team: {bowling_team}")

    # Get match details for batting team
    target = int(input("Enter Target Score: "))
    current_score = int(input("Enter Current Score: "))
    overs_remaining = float(input("Enter Overs Remaining: "))
    wickets_lost = int(input("Enter Wickets Lost: "))

    print("\nSelect Batsman on Strike:")
    display_list(players)
    batsman = get_choice(players, "Enter the number for Batsman on Strike: ")

    print("\nSelect Non-Striker:")
    display_list(players)
    non_striker = get_choice(players, "Enter the number for Non-Striker: ")

    print("\nSelect Bowler for Current Over:")
    display_list(bowlers)
    bowler = get_choice(bowlers, "Enter the number for Bowler: ")

    print("\nSelect Venue:")
    display_list(venues)
    venue = get_choice(venues, "Enter the number for Venue: ")

    # Calculate derived features
    balls_remaining = int(overs_remaining * 6)

    # Create a DataFrame with the input data
    input_data = {
        'batting_team': [batting_team],
        'bowling_team': [bowling_team],
        'batsman': [batsman],
        'bowler': [bowler],
        'venue': [venue],
        'toss_winner': [toss_winner],
        'toss_decision': [toss_decision],
        'overs_left': [overs_remaining],
        'current_score': [current_score],
        'wickets_lost': [wickets_lost],
        'balls_left': [balls_remaining],
    }
    
    df = pd.DataFrame(input_data)
    
    # Ensure the columns are consistent with model training
    categorical_cols = ['batting_team', 'bowling_team', 'batsman', 'bowler', 
                        'venue', 'toss_winner', 'toss_decision']

    # Encode categorical variables
    for col in categorical_cols:
        if col in df.columns:
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col])

    # -----------------------------
    # Predict Match Winner (Classification)
    # -----------------------------
    prediction = model.predict(df)
    winner = batting_team if prediction[0] == 1 else bowling_team
    probability = model.predict_proba(df)[0][prediction[0]]

    # -----------------------------
    # Predict Cluster (Clustering)
    # -----------------------------
    X_scaled = scaler.transform(df)
    cluster_label = kmeans.predict(X_scaled)[0]

    # -----------------------------
    # Final Result
    # -----------------------------
    print("\n🎯 Prediction Result:")
    print(f"Predicted Match Winner: {winner}")
    print(f"Winning Probability: {probability:.2f}")
    print(f"Predicted Match Cluster: {cluster_label}")

    # -----------------------------
    # Permutation Test
    # -----------------------------
    X = feature_df.drop(columns=['match_winner'])  # Assuming match_winner is your target column
    y = feature_df['match_winner']

    # Perform the permutation test
    original_accuracy, perm_accuracies, p_value, le_dict = permutation_test(model, X, y, categorical_cols)

    print(f"\nOriginal Model Accuracy: {original_accuracy:.4f}")
    print(f"P-value from Permutation Test: {p_value:.4f}")

    # Visualize the permutation test results (Non-blocking)
    plt.hist(perm_accuracies, bins=50, color='skyblue', edgecolor='black')
    plt.axvline(original_accuracy, color='red', linestyle='dashed', linewidth=2)
    plt.title("Permutation Test - Accuracy Distribution")
    plt.xlabel("Accuracy")
    plt.ylabel("Frequency")
    plt.show()  # Non-blocking show

    # Conclusion based on p-value
    if p_value < 0.05:
        print("The model's performance is statistically significant (p < 0.05).")
    else:
        print("The model's performance is not statistically significant (p >= 0.05).")

if __name__ == "__main__":
    predict_match_winner_and_cluster()
