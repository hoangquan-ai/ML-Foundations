import numpy as np

from neural_network import NeuralNetwork
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, log_loss

# XOR dataset
X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
y = np.array([[0], [1], [1], [0]])

# =====================================
# 1. Custom Neural Network
# =====================================

print("=" * 45)
print("CUSTOM NEURAL NETWORK")
print("=" * 45)

model = NeuralNetwork(
    input_size=2,
    hidden_size=2,
    output_size=1,
    learning_rate=1,
    epochs=30000,
    threshold=0.9,
    random_state=38
)

model.fit(X, y)

custom_proba = model.predict_proba(X).ravel()
custom_pred = model.predict(X).ravel()

print("\nCustom NN Results:")
print("Probability:", np.round(custom_proba, 4))
print("Prediction:", custom_pred)
print("Accuracy:", accuracy_score(y, custom_pred))
print("Final Loss:", model.loss_history[-1])


# =====================================
# 2. Scikit-learn Neural Network
# =====================================

print("\n" + "=" * 45)
print("SCIKIT-LEARN MLP CLASSIFIER")
print("=" * 45)

sk_model = MLPClassifier(
    hidden_layer_sizes=(16, ),
    activation="relu",
    solver="lbfgs",
    max_iter=2401,
    random_state=38,
    alpha=0.0
)

sk_model.fit(X, y.ravel())

sk_proba = sk_model.predict_proba(X)[:, 1]
sk_pred = sk_model.predict(X)

print("\nScikit-learn Results:")
print("Probability:", np.round(sk_proba, 4))
print("Prediction:", sk_pred)
print("Accuracy:", accuracy_score(y, sk_pred))
print("Final Loss:", log_loss(y, sk_proba))


# =====================================
# 3. Comparison
# =====================================

print("\n" + "=" * 45)
print("MODEL COMPARISON")
print("=" * 45)

print(f"{'Metric':<20} {'Custom NN':<15} {'Scikit-learn':<15}")
print("-" * 50)

print(
    f"{'Accuracy':<20} "
    f"{accuracy_score(y, custom_pred):<15.4f} "
    f"{accuracy_score(y, sk_pred):<15.4f}"
)

print(
    f"{'Log Loss':<20} "
    f"{log_loss(y, custom_proba):<15.6f} "
    f"{log_loss(y, sk_proba):<15.6f}"
)