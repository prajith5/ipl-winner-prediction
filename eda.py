# Import libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Load datasets
cricket_df = pd.read_csv("C:/Users/praji/OneDrive/Desktop/pa project/data/preprocessed/processed_cricket.csv")
matches_df = pd.read_csv("C:/Users/praji/OneDrive/Desktop/pa project/data/preprocessed/processed_matches.csv")
deliveries_df = pd.read_csv("C:/Users/praji/OneDrive/Desktop/pa project/data/preprocessed/processed_deliveries.csv")

# Basic EDA function
def basic_eda(df, name):
    print(f"\n--- {name} Dataset EDA ---\n")
    print("Shape:", df.shape)
    print("\nColumns:\n", df.columns.tolist())
    print("\nData Types:\n", df.dtypes)
    print("\nMissing Values:\n", df.isnull().sum())
    print("\nDescriptive Statistics:\n", df.describe(include='all'))
    print("\nNumber of Duplicate Rows:", df.duplicated().sum())
    print("-" * 50)

# Perform basic EDA
basic_eda(cricket_df, "Cricket")
basic_eda(matches_df, "Matches")
basic_eda(deliveries_df, "Deliveries")

# Utility: Clean numeric DataFrame
def clean_numeric_df(df):
    df_numeric = df.select_dtypes(include=np.number)
    df_numeric = df_numeric.dropna(axis=1, how='all')              # Drop columns with all NaNs
    df_numeric = df_numeric.loc[:, df_numeric.nunique() > 1]       # Drop constant columns
    df_numeric = df_numeric.fillna(0)                               # Fill remaining NaNs
    return df_numeric

# Plotting functions
def plot_distributions(df, name):
    numeric_cols = df.select_dtypes(include=np.number).columns
    if len(numeric_cols) > 0:
        df[numeric_cols].hist(figsize=(15, 10), bins=30)
        plt.suptitle(f"Histogram: Numeric Distributions in {name} Dataset", fontsize=16)
        plt.show()

def plot_correlation_heatmap(df, name):
    numeric_df = clean_numeric_df(df)
    if not numeric_df.empty:
        plt.figure(figsize=(14, 10))
        sns.heatmap(numeric_df.corr(), annot=True, cmap='coolwarm', fmt=".2f")
        plt.title(f"Correlation Heatmap for {name} Dataset")
        plt.show()
    else:
        print(f"No valid numeric columns with variance in {name} dataset.")

def plot_top_categories(df, column, name):
    if column in df.columns:
        top_categories = df[column].value_counts().head(10)
        plt.figure(figsize=(10, 6))
        sns.barplot(x=top_categories.values, y=top_categories.index, palette="viridis")
        plt.title(f"Top 10 {column.title()} in {name} Dataset")
        plt.xlabel("Count")
        plt.ylabel(column.title())
        plt.show()

def plot_boxplot(df, column, name):
    if column in df.columns:
        plt.figure(figsize=(10, 6))
        sns.boxplot(data=df, x=column)
        plt.title(f"Boxplot of {column} in {name} Dataset")
        plt.xlabel(column)
        plt.show()

def plot_pie_chart(df, column, name):
    if column in df.columns:
        pie_data = df[column].value_counts().head(5)
        plt.figure(figsize=(8, 8))
        plt.pie(pie_data, labels=pie_data.index, autopct='%1.1f%%', startangle=140, colors=sns.color_palette('pastel'))
        plt.title(f"Pie Chart of {column} in {name} Dataset")
        plt.show()

# Apply plots
# Cricket Dataset
plot_distributions(cricket_df, "Cricket")
plot_correlation_heatmap(cricket_df, "Cricket")

# Matches Dataset
plot_distributions(matches_df, "Matches")
plot_correlation_heatmap(matches_df, "Matches")
plot_top_categories(matches_df, "winner", "Matches")
plot_pie_chart(matches_df, "result", "Matches")

# Deliveries Dataset
plot_distributions(deliveries_df, "Deliveries")
plot_correlation_heatmap(deliveries_df, "Deliveries")
plot_top_categories(deliveries_df, "batsman", "Deliveries")
plot_boxplot(deliveries_df, "total_runs", "Deliveries")
