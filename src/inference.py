import numpy as np
import joblib

# --- Load saved objects ---
xgb_model = joblib.load("models/xgb_wine_model.pkl")
le = joblib.load("models/label_encoder.pkl")
scaler = joblib.load("models/scaler.pkl")
wine_type_encoder = joblib.load("models/wine_type_encoder.pkl")

# --- Define feature names (after preprocessing) ---
feature_names = [
    "wine_type",  # Added wine_type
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
    user_data = []

    # Wine type input
    while True:
        wine_type_input = input("Wine type (red/white): ").strip().lower()
        if wine_type_input in wine_type_encoder.classes_:
            encoded_type = wine_type_encoder.transform([wine_type_input])[0]
            user_data.append(encoded_type)
            break
        else:
            print("Invalid input! Please enter 'red' or 'white'.")

    # Other features
    print("Enter numeric values for the following features:")
    for feature in feature_names[1:]:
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
