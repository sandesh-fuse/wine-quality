from sklearn.metrics import f1_score, classification_report
import joblib
import warnings

warnings.filterwarnings("ignore")


def evaluate_model():
    xgb = joblib.load("models/xgb_wine_model.pkl")
    X_test_scaled, y_test, le = joblib.load("models/test_data.pkl")
    y_pred = xgb.predict(X_test_scaled)

    f1 = f1_score(y_test, y_pred, average="weighted")
    print("Weighted F1 Score:", f1)
    print(
        "\nClassification Report:\n",
        classification_report(y_test, y_pred, target_names=le.classes_.astype(str)),
    )


if __name__ == "__main__":
    evaluate_model()
