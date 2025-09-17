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

    # Columns to drop (except wine_type)
    columns_to_drop = [
        "chlorides",
        "pH",
        "free sulfur dioxide",
        "citric acid",
    ]

    print(f"Dropping columns: {columns_to_drop}")
    df_cleaned = df.drop(columns=columns_to_drop)

    # Encode wine_type
    le_type = LabelEncoder()
    df_cleaned["wine_type"] = le_type.fit_transform(df_cleaned["wine_type"])
    print("Encoded 'wine_type' column.")

    # Feature/target split
    print("Separating features and target...")
    X = df_cleaned.drop(columns=["quality"])
    y = df_cleaned["quality"]

    print(f"Features selected: {list(X.columns)}")
    print(f"Feature matrix shape: {X.shape}")
    print(f"Target distribution: {y.value_counts().sort_index().to_dict()}")

    # Train/test split
    print("\nSplitting data...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    # Scaling
    print("Scaling features...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Save scaler for inference
    os.makedirs("models", exist_ok=True)
    joblib.dump(scaler, "models/scaler.pkl")
    print("Scaler saved to 'models/scaler.pkl'")

    # Label encode target
    print("Encoding target labels...")
    le_target = LabelEncoder()
    y_train_encoded = le_target.fit_transform(y_train)
    y_test_encoded = le_target.transform(y_test)
    joblib.dump(le_target, "models/label_encoder.pkl")
    print("Label encoder saved to 'models/label_encoder.pkl'")

    # Save wine_type encoder for inference if needed
    joblib.dump(le_type, "models/wine_type_encoder.pkl")
    print("Wine type encoder saved to 'models/wine_type_encoder.pkl'")

    return (
        X_train_scaled,
        X_test_scaled,
        y_train_encoded,
        y_test_encoded,
        le_target,
        scaler,
    )
