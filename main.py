import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# 1. Load dataset
housing = fetch_california_housing()
X, y = housing.data, housing.target  # X: (20640, 8), y: (20640,)

# 2. Split into 80% train, 20% test
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print(f"Training samples: {X_train.shape[0]}, Features: {X_train.shape[1]}")
print(f"Testing samples:  {X_test.shape[0]}")

# Calculate mean and std ONLY from the training set (prevents data leakage!)
mean = np.mean(X_train, axis=0)
std = np.std(X_train, axis=0)

X_train_scaled = (X_train - mean) / std
X_test_scaled = (X_test - mean) / std

class LinearRegressionScratch:
    def __init__(self, learning_rate=0.01, iterations=1000):
        self.lr = learning_rate
        self.iterations = iterations
        self.weights = None
        self.bias = None
        self.loss_history = []

    def fit(self, X, y):
        n_samples, n_features = X.shape
        # Start with zeros
        self.weights = np.zeros(n_features)
        self.bias = 0.0
        self.loss_history = []

        for i in range(self.iterations):
            # 1. Prediction
            y_pred = np.dot(X, self.weights) + self.bias

            # 2. Loss (MSE)
            loss = np.mean((y_pred - y) ** 2)
            self.loss_history.append(loss)

            # 3. Gradients
            dw = (2 / n_samples) * np.dot(X.T, (y_pred - y))
            db = (2 / n_samples) * np.sum(y_pred - y)

            # 4. Update parameters
            self.weights -= self.lr * dw
            self.bias -= self.lr * db

    def predict(self, X):
        return np.dot(X, self.weights) + self.bias

# --- Experiment A: Compare Learning Rates (on scaled data) ---
learning_rates = [0.001, 0.01, 0.1]
plt.figure(figsize=(10, 5))

for lr in learning_rates:
    model = LinearRegressionScratch(learning_rate=lr, iterations=500)
    model.fit(X_train_scaled, y_train)
    plt.plot(model.loss_history, label=f"LR = {lr}")

plt.title("Effect of Learning Rate on Loss (Scaled Data)")
plt.xlabel("Iterations")
plt.ylabel("MSE Loss")
plt.legend()
plt.grid(True)
plt.savefig("learning_rate_comparison.png")
plt.show()

# --- Experiment B: Effect of Unscaled Data ---
unscaled_model = LinearRegressionScratch(learning_rate=0.01, iterations=100)
unscaled_model.fit(X_train, y_train)
print("\nUnscaled data final loss (likely explodes to inf/nan):", unscaled_model.loss_history[-1])

# --- Train your final custom model ---
custom_model = LinearRegressionScratch(learning_rate=0.05, iterations=1000)
custom_model.fit(X_train_scaled, y_train)
y_pred_custom = custom_model.predict(X_test_scaled)

# Train sklearn model
sk_model = LinearRegression()
sk_model.fit(X_train_scaled, y_train)
y_pred_sk = sk_model.predict(X_test_scaled)

# Evaluation helper
def print_metrics(name, y_true, y_pred):
    mse = mean_squared_error(y_true, y_pred)
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    print(f"{name:22} | MSE: {mse:.4f} | MAE: {mae:.4f} | R²: {r2:.4f}")

print("\n--- Model Comparison (Test Set) ---")
print_metrics("Custom NumPy Model", y_test, y_pred_custom)
print_metrics("Scikit-Learn Model", y_test, y_pred_sk)