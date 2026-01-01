import os

def save_features(df, path="data/processed/features/flood_features.csv"):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_csv(path, index=False)
    print(f"Features saved to: {path}")
