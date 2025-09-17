# Wine Quality Prediction

This project predicts wine quality (red and white wines) using **XGBoost** and a preprocessed wine dataset. It includes data preprocessing, model training, evaluation, and terminal-based inference.

---

## Project Structure

```
wine-quality/
├─ src/
│  ├─ data_loading.py
│  ├─ data_preprocessing.py
│  ├─ train_model.py
│  ├─ evaluate.py
│  └─ predict_terminal.py
├─ models/
│  ├─ xgb_wine_model.pkl
│  ├─ scaler.pkl
│  └─ label_encoder.pkl
├─ README.md
└─ requirements.txt
```

---

## Setup

1. **Clone the repository**:

```bash
git clone <repository-url>
cd wine-quality
```

2. **Install dependencies**:

```bash
pip install -r requirements.txt
```

Make sure you have:

* `pandas`
* `numpy`
* `scikit-learn`
* `xgboost`
* `joblib`

---

## Data Preprocessing

The preprocessing pipeline (`get_cleaned_data`) does the following:

1. Loads the wine dataset using `load_wine_data()`.
2. Drops unnecessary or highly correlated columns:

   * `wine_type`, `chlorides`, `pH`, `free sulfur dioxide`, `citric acid`
3. Splits data into features (`X`) and target (`quality`).
4. Performs **train/test split**.
5. Scales numeric features using `StandardScaler`.
6. Encodes labels using `LabelEncoder`.
7. Saves `scaler.pkl` and `label_encoder.pkl` in `models/` for inference.

---

## Model Training

Run the training script:

```bash
python src/model/train_model.py
```

This will:

* Train an **XGBoost classifier**.
* Save the trained model to `models/xgb_wine_model.pkl`.
* Save the test data (`X_test`, `y_test`, `LabelEncoder`) to `models/test_data.pkl`.
* Save the `StandardScaler` for future inference.

---

## Model Evaluation

To evaluate the saved model:

```bash
python src/model/evaluate.py
```

This will:

* Load the saved XGBoost model and test data.
* Print the **Weighted F1 Score**.
* Print the **classification report** with original wine quality labels.

---

## Inference (Terminal Input)

You can predict wine quality for custom input using:

```bash
python src/model/predict_terminal.py
```

* Enter values for the features one by one:

  * `fixed acidity`, `volatile acidity`, `residual sugar`, `total sulfur dioxide`, `density`, `sulphates`, `alcohol`
* The script scales the input using the saved `scaler.pkl`.
* It predicts and outputs the **wine quality** using the saved model and label encoder.

---

## Notes

* Always save and load the **scaler** and **label encoder** to ensure consistent preprocessing between training and inference.
* The pipeline is modular: you can update `data_preprocessing.py` to include new features or preprocessing steps without changing the training or inference scripts.

---