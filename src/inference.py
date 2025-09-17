import numpy as np
import joblib

# --- Load saved objects ---
xgb_model = joblib.load("models/xgb_wine_model.pkl")
le = joblib.load("models/label_encoder.pkl")
scaler = joblib.load("models/scaler.pkl")  # Must have been saved during training

# --- Define feature names (after preprocessing) ---
feature_names = [
    "fixed acidity",
    "volatile acidity",
    "residual sugar",
    "total sulfur dioxide",
    "density",
    "sulphates",
    "alcohol",
]


# --- Function to get user input ---
def get_user_input():
    print("Enter values for the following features:")
    user_data = []
    for feature in feature_names:
        while True:
            try:
                value = float(input(f"{feature}: "))
                user_data.append(value)
                break
            except ValueError:
                print("Invalid input! Please enter a numeric value.")
    return np.array(user_data).reshape(1, -1)


# --- Main inference ---
if __name__ == "__main__":
    user_input = get_user_input()

    # Scale the input
    user_input_scaled = scaler.transform(user_input)

    # Predict
    y_pred_encoded = xgb_model.predict(user_input_scaled)
    y_pred = le.inverse_transform(y_pred_encoded)

    print(f"\nPredicted Wine Quality: {y_pred[0]}")
