# src/baselines.py
# Baseline models: KNN, SVR, Random Forest, XGBoost
# We run all of them and record Mean Euclidean Distance error.
# This is the benchmark our neural network needs to beat.

import numpy as np
from sklearn.neighbors import KNeighborsRegressor
from sklearn.svm import SVR
from sklearn.multioutput import MultiOutputRegressor
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from sklearn.metrics import mean_squared_error
import joblib, json, os
from src.preprocess import load_and_preprocess


def euclidean_distance(y_true, y_pred):
    """
    Mean Euclidean distance between predicted and actual (x, y) pairs.
    This is more intuitive than MSE for localization — it tells you
    how many 'units' away the prediction is on average.
    """
    return np.mean(np.sqrt(np.sum((y_true - y_pred) ** 2, axis=1)))


def run_baselines():
    X_train, X_test, y_train, y_test, scaler_X, scaler_y = load_and_preprocess()
    
    results = {}
    
    models = {
        "KNN": KNeighborsRegressor(n_neighbors=5, n_jobs=-1),
        
        # SVR only does single output, so we wrap it in MultiOutputRegressor
        # to handle both LONGITUDE and LATITUDE simultaneously
        "SVR": MultiOutputRegressor(SVR(kernel="rbf", C=10, epsilon=0.1), n_jobs=-1),
        
        "RandomForest": RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1),
        
        "XGBoost": MultiOutputRegressor(
            XGBRegressor(n_estimators=100, learning_rate=0.1, random_state=42, verbosity=0),
            n_jobs=-1
        ),
    }
    
    for name, model in models.items():
        print(f"\nTraining {name}...")
        model.fit(X_train, y_train)
        
        y_pred = model.predict(X_test)
        error  = euclidean_distance(y_test, y_pred)
        rmse   = np.sqrt(mean_squared_error(y_test, y_pred))
        
        results[name] = {"mean_euclidean_distance": round(error, 4), "rmse": round(rmse, 4)}
        print(f"  {name} → Mean Euclidean Distance: {error:.4f} | RMSE: {rmse:.4f}")
        
        # Save each trained model
        joblib.dump(model, f"models/{name.lower()}_model.pkl")
    
    # Save results to JSON for later comparison
    os.makedirs("results", exist_ok=True)
    with open("results/baseline_results.json", "w") as f:
        json.dump(results, f, indent=2)
    print("\nBaseline results saved to results/baseline_results.json")
    
    return results


if __name__ == "__main__":
    run_baselines()