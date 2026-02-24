import pandas as pd

def load_dataset(path):
    df = pd.read_csv(path)
    return df

def select_features(df):
    X = df[['Annual Income (k$)', 'Spending Score (1-100)']]
    return X