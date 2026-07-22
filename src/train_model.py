"""
train_model.py
---------------
Phase 5 (Model Building) + Phase 6 (Model Evaluation).

Trains Linear Regression, Decision Tree Regressor, and Random Forest Regressor,
compares them, and saves the best-performing model to models/student_model.pkl.

Also saves the correlation heatmap and feature importance plots to images/.

Run:
    python src/train_model.py
"""

import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from preprocess import run_preprocessing
from utils import get_feature_columns, TARGET_COL

MODEL_PATH = "models/student_model.pkl"
HEATMAP_PATH = "images/correlation_heatmap.png"
FEATURE_IMPORTANCE_PATH = "images/feature_importance.png"


def evaluate(y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_true, y_pred)
    return {"MAE": mae, "MSE": mse, "RMSE": rmse, "R2": r2}


def main():
    # ---- Load cleaned data ----
    df = run_preprocessing(save=True)

    feature_cols = get_feature_columns()
    X = df[feature_cols]
    y = df[TARGET_COL]

    # ---- Correlation heatmap (saved here since it needs the numeric-encoded df) ----
    plt.figure(figsize=(8, 6))
    corr = df[feature_cols + [TARGET_COL]].corr()
    im = plt.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
    plt.colorbar(im, label="Correlation")
    plt.xticks(range(len(corr.columns)), corr.columns, rotation=45, ha="right")
    plt.yticks(range(len(corr.columns)), corr.columns)
    for i in range(len(corr.columns)):
        for j in range(len(corr.columns)):
            plt.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=7)
    plt.title("Correlation Heatmap")
    plt.tight_layout()
    plt.savefig(HEATMAP_PATH, dpi=150)
    plt.close()
    print(f"Saved {HEATMAP_PATH}")

    # ---- Train/test split ----
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    models = {
        "Linear Regression": LinearRegression(),
        "Decision Tree Regressor": DecisionTreeRegressor(max_depth=6, random_state=42),
        "Random Forest Regressor": RandomForestRegressor(
            n_estimators=200, max_depth=8, random_state=42
        ),
    }

    results = {}
    trained_models = {}

    for name, model in models.items():
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        metrics = evaluate(y_test, preds)
        results[name] = metrics
        trained_models[name] = model
        print(f"\n{name}")
        for k, v in metrics.items():
            print(f"  {k}: {v:.4f}")

    # ---- Compare models: pick the one with highest R2 ----
    results_df = pd.DataFrame(results).T.sort_values("R2", ascending=False)
    print("\n=== Model Comparison (sorted by R2) ===")
    print(results_df)

    best_model_name = results_df.index[0]
    best_model = trained_models[best_model_name]
    print(f"\nSelected final model: {best_model_name}")
    print(
        "Reason: it achieved the highest R2 score (best variance explained) "
        "combined with the lowest RMSE/MAE among the three candidates on the held-out test set."
    )

    # ---- Feature importance plot (tree-based models only) ----
    if hasattr(best_model, "feature_importances_"):
        importances = pd.Series(best_model.feature_importances_, index=feature_cols)
        importances = importances.sort_values(ascending=True)
        plt.figure(figsize=(8, 6))
        importances.plot(kind="barh", color="#4C72B0")
        plt.title(f"Feature Importance ({best_model_name})")
        plt.xlabel("Importance")
        plt.tight_layout()
        plt.savefig(FEATURE_IMPORTANCE_PATH, dpi=150)
        plt.close()
        print(f"Saved {FEATURE_IMPORTANCE_PATH}")
    else:
        # For Linear Regression, use absolute coefficient magnitude as a proxy
        importances = pd.Series(np.abs(best_model.coef_), index=feature_cols)
        importances = importances.sort_values(ascending=True)
        plt.figure(figsize=(8, 6))
        importances.plot(kind="barh", color="#4C72B0")
        plt.title(f"Feature Importance (|coefficient|) - {best_model_name}")
        plt.xlabel("Absolute Coefficient")
        plt.tight_layout()
        plt.savefig(FEATURE_IMPORTANCE_PATH, dpi=150)
        plt.close()
        print(f"Saved {FEATURE_IMPORTANCE_PATH}")

    # ---- Save the best model + metadata ----
    joblib.dump(
        {
            "model": best_model,
            "model_name": best_model_name,
            "feature_columns": feature_cols,
            "metrics": results[best_model_name],
        },
        MODEL_PATH,
    )
    print(f"\nSaved final model to {MODEL_PATH}")


if __name__ == "__main__":
    main()
