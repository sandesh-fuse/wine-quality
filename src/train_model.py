from xgboost import XGBClassifier
import joblib
from src.data_preprocessing import get_cleaned_data
import os


def train_xgb():
    # Get cleaned data, now also returns scaler
    X_train_scaled, X_test_scaled, y_train, y_test, le, scaler = get_cleaned_data()

    xgb = XGBClassifier(
        use_label_encoder=False,
        eval_metric="mlogloss",
        n_estimators=200,
        max_depth=5,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
    )

    print("\nTraining XGBoost model...")
    xgb.fit(X_train_scaled, y_train)

    # --- Save for inference ---
    os.makedirs("models", exist_ok=True)
    joblib.dump(xgb, "models/xgb_wine_model.pkl")
    print("Trained XGBoost model saved to 'models/xgb_wine_model.pkl'")

    joblib.dump((X_test_scaled, y_test, le), "models/test_data.pkl")
    print("Test data saved to 'models/test_data.pkl' for evaluation.")

    joblib.dump(scaler, "models/scaler.pkl")
    print("Scaler saved to 'models/scaler.pkl' for inference.")

    return xgb


if __name__ == "__main__":
    train_xgb()
