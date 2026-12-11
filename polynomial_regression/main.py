import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.linear_model import LinearRegression as SklearnLinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

from polynomial_regression import PolynomialRegression

DEGREE = 2

# =====================================
# 1. Load dataset
# =====================================
diabetes = load_diabetes()

X = diabetes.data
y = diabetes.target

print("Dataset shape: ", X.shape)
print("Target shape: ", y.shape)
print("Features: ", diabetes.feature_names)

# =====================================
# 2. Split dataset
# =====================================

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# =====================================
# 3. Scale data
# =====================================

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# =====================================
# 4. Train custom Polynomial Regression
# =====================================

np.random.seed(42)

custom_model = PolynomialRegression(
    degree=DEGREE,
    learning_rate=0.05,
    iters=20000,
    method="gradients_descent")

custom_model.fit(X_train, y_train)

custom_predictions = custom_model.predict(X_test)

print("\nNumber of polynomial features: ", custom_model.n_features)

# =====================================
# 5. Train Scikit-learn Polynomial Regression
# =====================================
# Same steps as the custom model:
# polynomial expansion -> standardize -> linear regression

sklearn_model = make_pipeline(
    PolynomialFeatures(degree=DEGREE, include_bias=False),
    StandardScaler(),
    SklearnLinearRegression()
)

sklearn_model.fit(X_train, y_train)

sklearn_predictions = sklearn_model.predict(X_test)

sklearn_lr = sklearn_model.named_steps["linearregression"]

# =====================================
# 6. Evaluation function
# =====================================

def evaluate_model(y_true, y_pred):
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)

    return {
       "MSE": mse,
       "RMSE": rmse,
       "MAE": mae,
       "R2": r2
    }

# =====================================
# 7. Compare performance
# =====================================

custom_results = evaluate_model(y_test, custom_predictions)

sklearn_result = evaluate_model(y_test, sklearn_predictions)

results = pd.DataFrame([custom_results, sklearn_result], index=["Custom", "Scikit-learn"])

print("\n===== MODEL COMPARISON =====")
print(results)

# =====================================
# 8. Compare model parameters
# =====================================

print("\n===== MODEL PARAMETERS =====")

params = pd.DataFrame({
    "Custom": custom_model.weights,
    "Scikit-learn": sklearn_lr.coef_
})

print("Weights (first 10): ")
print(params.head(10))

print("Custom bias: ")
print(custom_model.bias)

print("Scikit-learn intercept: ")
print(sklearn_lr.intercept_)

print("Max |w_custom - w_sklearn|: ")
print(np.max(np.abs(custom_model.weights - sklearn_lr.coef_)))

# =====================================
# 9. Compare predictions
# =====================================

comparison = pd.DataFrame({
    "Actual": y_test,
    "Custom Prediction": custom_predictions,
    "Sklearn Prediction": sklearn_predictions
})

print("\n===== PREDICTION COMPARISON =====")
print(comparison.head(10))

# =====================================
# 10. Plot actual vs predictions
# =====================================

plt.figure(figsize=(10, 6))

plt.scatter(
    y_test,
    custom_predictions,
    label="Custom Polynomial Regression",
    alpha=0.7
)

plt.scatter(
    y_test,
    sklearn_predictions,
    label="Scikit-learn",
    alpha=0.7
)

min_value = min(y_test.min(), custom_predictions.min(),
             sklearn_predictions.min())

max_value = max(y_test.max(), custom_predictions.max(),
             sklearn_predictions.max())

plt.plot(
    [min_value, max_value],
    [min_value, max_value],
    "r--",
    label="Perfect Prediction"
)

plt.xlabel("Actual Values")
plt.ylabel("Predicted Values")
plt.title(f"Actual vs Predicted (Polynomial degree={DEGREE})")
plt.legend()
plt.grid(True)
plt.show()

# =====================================
# 11. Plot loss curve
# =====================================

plt.figure(figsize=(10, 5))

plt.plot(
    custom_model.loss_history,
    label="Custom Gradient Descent"
)

plt.yscale("log")
plt.xlabel("Epoch")
plt.ylabel("Loss (log scale)")
plt.title("Training Loss Curve")
plt.legend()
plt.grid(True)
plt.show()

# =====================================
# 12. Plot polynomial curve along one feature
# =====================================

feature_name = "bmi"
feature_idx = diabetes.feature_names.index(feature_name)

x_line = np.linspace(X_train[:, feature_idx].min(), X_train[:, feature_idx].max(), 300)

# Other features fixed at their mean (= 0 after StandardScaler)
X_grid = np.zeros((len(x_line), X_train.shape[1]))
X_grid[:, feature_idx] = x_line

plt.figure(figsize=(10, 6))

plt.scatter(X_test[:, feature_idx], y_test, alpha=0.5, color="gray", label="Test data")

plt.plot(x_line, custom_model.predict(X_grid), linewidth=2, label="Custom Polynomial")
plt.plot(x_line, sklearn_model.predict(X_grid), "--", linewidth=2, label="Scikit-learn")

plt.xlabel(f"{feature_name} (scaled)")
plt.ylabel("Target")
plt.title(f"Prediction vs {feature_name} (other features = mean)")
plt.legend()
plt.grid(True)
plt.show()

# =====================================
# 13. Synthetic 1D demo: linear vs polynomial
# =====================================

rng = np.random.default_rng(0)
x = rng.uniform(-3, 3, 200)
y_syn = 2 * x**2 - 3 * x + 1 + rng.normal(0, 1, 200)

poly_model = PolynomialRegression(degree=2, learning_rate=0.05, iters=5000,
                                  method="gradients_descent").fit(x, y_syn)
line_model = PolynomialRegression(degree=1, learning_rate=0.05, iters=5000,
                                  method="gradients_descent").fit(x, y_syn)

x_line = np.linspace(-3, 3, 300)

plt.figure(figsize=(10, 6))
plt.scatter(x, y_syn, alpha=0.5, color="gray", label="Data")
plt.plot(x_line, line_model.predict(x_line), linewidth=2, label="Degree 1 (linear)")
plt.plot(x_line, poly_model.predict(x_line), linewidth=2, label="Degree 2 (polynomial)")
plt.xlabel("x")
plt.ylabel("y")
plt.title("Linear vs Polynomial fit")
plt.legend()
plt.grid(True)
plt.show()