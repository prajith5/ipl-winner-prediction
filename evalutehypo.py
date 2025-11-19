import pandas as pd
import joblib
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from scipy.stats import binomtest

# Load your trained model
model = joblib.load("C:/Users/praji/OneDrive/Desktop/pa project/models/best_model.pkl")

# Load feature matrix
data = pd.read_csv("C:/Users/praji/OneDrive/Desktop/pa project/data/feature_matrix.csv")

# Prepare Data
# Encode categorical columns
categorical_cols = ['batting_team', 'bowling_team', 'batsman', 'bowler', 'venue', 'toss_winner', 'toss_decision']
le = LabelEncoder()
for col in categorical_cols:
    data[col] = le.fit_transform(data[col])

# Features and Target
X = data.drop(columns=['match_winner'])
y = data['match_winner']

# 🚨 NEW: Split into train and test sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# Predict only on test data
y_pred = model.predict(X_test)

# Compare Predictions
correct_predictions = (y_pred == y_test).sum()
total_predictions = len(y_test)

# Apply Sign Test
p_value = binomtest(correct_predictions, total_predictions, p=0.5, alternative='greater')

# Print Result
print("\n🔍 Non-Parametric Hypothesis Testing (Sign Test) Result (After Train-Test Split):")
print(f"Correct Predictions: {correct_predictions}/{total_predictions}")
print(f"P-Value: {p_value.pvalue:.4f}")

if p_value.pvalue < 0.05:
    print("✅ Result: Reject Null Hypothesis. Model is statistically better than random guessing.")
else:
    print("❌ Result: Fail to Reject Null Hypothesis. Model performance needs improvement.")
