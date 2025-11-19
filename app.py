from flask import Flask, render_template, request
import pandas as pd
import joblib
from sklearn.preprocessing import LabelEncoder

app = Flask(__name__)

# Load Models
model = joblib.load('C:/Users/praji/OneDrive/Desktop/pa project/models/best_model.pkl')
scaler = joblib.load('C:/Users/praji/OneDrive/Desktop/pa project/models/kmeans_scaler.pkl')
kmeans = joblib.load('C:/Users/praji/OneDrive/Desktop/pa project/models/kmeans_model.pkl')
feature_df = pd.read_csv("C:/Users/praji/OneDrive/Desktop/pa project/data/feature_matrix.csv")

# Prepare selection lists
teams = sorted(feature_df['batting_team'].unique())
players = sorted(feature_df['batsman'].unique())
bowlers = sorted(feature_df['bowler'].unique())
venues = sorted(feature_df['venue'].unique())

categorical_cols = ['batting_team', 'bowling_team', 'batsman', 'bowler', 'venue', 'toss_winner', 'toss_decision']

@app.route('/')
def home():
    return render_template('index.html', teams=teams, players=players, bowlers=bowlers, venues=venues)

@app.route('/predict', methods=['POST'])
def predict():
    data = request.form

    # Extract Data
    team_a = data['team_a']
    team_b = data['team_b']
    toss_winner = data['toss_winner']
    toss_decision = data['toss_decision']
    batting_team = team_a if toss_decision == 'bat' else (team_b if toss_winner == team_a else team_a)
    bowling_team = team_b if batting_team == team_a else team_a

    target = int(data['target'])
    current_score = int(data['current_score'])
    overs_remaining = float(data['overs_remaining'])
    wickets_lost = int(data['wickets_lost'])
    batsman = data['batsman']
    non_striker = data['non_striker']
    bowler = data['bowler']
    venue = data['venue']

    balls_remaining = int(overs_remaining * 6)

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

    # Encode
    for col in categorical_cols:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col])

    # Prediction
    prediction = model.predict(df)
    winner = batting_team if prediction[0] == 1 else bowling_team
    probability = model.predict_proba(df)[0][prediction[0]]

    # Clustering
    X_scaled = scaler.transform(df)
    cluster_label = kmeans.predict(X_scaled)[0]

    return render_template('result.html', winner=winner, probability=probability, cluster=cluster_label)

if __name__ == "__main__":
    app.run(debug=True)
