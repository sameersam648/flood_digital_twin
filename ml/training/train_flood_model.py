import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
import joblib

def train_flood_model(feature_path, model_path):
    df = pd.read_csv(feature_path)

    # 🔥 SAMPLE DATA (10% only)
    df = df.sample(frac=0.1, random_state=42)

    X = df[["elevation", "slope"]]
    y = df["elevation"]  # placeholder target

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = RandomForestRegressor(
        n_estimators=50,
        max_depth=10,
        n_jobs=-1
    )

    model.fit(X_train, y_train)

    joblib.dump(model, model_path)

    print("✅ Model trained successfully on reduced dataset!")
