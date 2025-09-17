from sklearn.metrics import f1_score, classification_report
import joblib
import warnings

warnings.filterwarnings("ignore")


def evaluate_model():
    # Load trained XGBoost model
    xgb = joblib.load("models/xgb_wine_model.pkl")

    # Load test data (X_test_scaled, y_test, label encoder)
    X_test_scaled, y_test, le = joblib.load("models/test_data.pkl")

    # Predict
    y_pred = xgb.predict(X_test_scaled)

    # Weighted F1 score
    f1 = f1_score(y_test, y_pred, average="weighted")
    print("Weighted F1 Score:", f1)

    # Classification report with original labels
    print(
        "\nClassification Report:\n",
        classification_report(y_test, y_pred, target_names=le.classes_.astype(str)),
    )


if __name__ == "__main__":
    evaluate_model()
