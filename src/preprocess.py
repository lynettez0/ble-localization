import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
import joblib
import os

def load_and_preprocess(train_path="data/trainingData.csv", val_path="data/validationData.csv"):
    # ── Load ──────────────────────────────────────────────────────────────
    train_df = pd.read_csv(train_path)
    val_df   = pd.read_csv(val_path)
    df = pd.concat([train_df, val_df], axis=0).reset_index(drop=True)

    # ── Identify beacon columns ────────────────────────────────────────────
    wap_cols = [c for c in df.columns if c.startswith("WAP")]

    # ── Replace "not detected" value ───────────────────────────────────────
    # The dataset uses 100 to mean "beacon not detected".
    # We replace it with -100 (a very weak signal) so the model treats it
    # as a real, very negative RSSI rather than a meaningless placeholder.
    df[wap_cols] = df[wap_cols].replace(100, -100)

    # ── Features and targets ───────────────────────────────────────────────
    # X = the 520 RSSI values (one per beacon)
    # y = (LONGITUDE, LATITUDE) — the 2D position we want to predict
    X = df[wap_cols].values
    y = df[["LONGITUDE", "LATITUDE"]].values

    # ── Scaling ────────────────────────────────────────────────────────────
    # MinMaxScaler maps everything to [0, 1].
    # We fit ONLY on training data, then apply the same transform to test.
    # This prevents data leakage 
    scaler_X = MinMaxScaler()
    scaler_y = MinMaxScaler()

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    X_train = scaler_X.fit_transform(X_train)
    X_test  = scaler_X.transform(X_test)       # use .transform(), not .fit_transform()
    
    y_train = scaler_y.fit_transform(y_train)
    y_test  = scaler_y.transform(y_test)

    os.makedirs("models", exist_ok=True)
    joblib.dump(scaler_X, "models/scaler_X.pkl")
    joblib.dump(scaler_y, "models/scaler_y.pkl")
    print("Scalers saved to models/")
    
    print(f"X_train: {X_train.shape}, X_test: {X_test.shape}")
    print(f"y_train: {y_train.shape}, y_test: {y_test.shape}")
    
    return X_train, X_test, y_train, y_test, scaler_X, scaler_y


if __name__ == "__main__":
    load_and_preprocess()