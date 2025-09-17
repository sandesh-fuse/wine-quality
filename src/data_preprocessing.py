import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
import joblib
import os
from src.data_loading import load_wine_data


def get_cleaned_data(test_size=0.2, random_state=42):
    """Full preprocessing pipeline: load, clean, split, scale, encode"""

    print("Loading data...")
    df = load_wine_data()

    # Columns to drop
    columns_to_drop = [
        "wine_type",
        "chlorides",
        "pH",
        "free sulfur dioxide",
        "citric acid",
    ]

    print(f"Dropping columns: {columns_to_drop}")
    df_cleaned = df.drop(columns=columns_to_drop)

    print(f"Remaining columns: {list(df_cleaned.columns)}")
    print(f"Data shape after cleaning: {df_cleaned.shape}")

    # --- Feature/Target split ---
    print("Separating features and target...")
    X = df_cleaned.drop(columns=["quality"])
    y = df_cleaned["quality"]

    print(f"Features selected: {list(X.columns)}")
    print(f"Feature matrix shape: {X.shape}")
    print(f"Target distribution: {y.value_counts().sort_index().to_dict()}")

    # --- Train/Test Split + Scaling ---
    print("\nSplitting data...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    print(f"Training set size: {X_train.shape[0]} samples")
    print(f"Test set size: {X_test.shape[0]} samples")

    print("Scaling features...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Save for inference
    os.makedirs("models", exist_ok=True)
    joblib.dump(scaler, "models/scaler.pkl")
    print("Scaler saved to 'models/scaler.pkl'")

    # --- Label Encoding ---
    print("Encoding labels...")
    le = LabelEncoder()
    y_train_encoded = le.fit_transform(y_train)
    y_test_encoded = le.transform(y_test)

    os.makedirs("models", exist_ok=True)
    joblib.dump(le, "models/label_encoder.pkl")
    print("Label encoder saved to 'models/label_encoder.pkl'")

    return X_train_scaled, X_test_scaled, y_train_encoded, y_test_encoded, le


if __name__ == "__main__":
    X_train, X_test, y_train, y_test, le = get_cleaned_data()
    print("X_train shape:", X_train.shape)
    print("X_test shape:", X_test.shape)
    print("y_train distribution:", np.bincount(y_train))
