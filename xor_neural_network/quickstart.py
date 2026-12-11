import numpy as np

# Initialize X, y
X = np.array([[0, 0], [1, 0], [0, 1], [1, 1]])
y = np.array([[0], [1], [1], [0]])

# Initialize random rng
rng = np.random.default_rng(38)

# Initialize weights and bias
w1, b1 = rng.normal(size=(2, 2)), np.zeros(2)
w2, b2 = rng.normal(size=(2, 1)), np.zeros(1)

# ReLU and sigmoid function
relu = lambda z : np.maximum(0, z)
sigmoid = lambda z : 1 / (1 + np.exp(-z))

# Initialize learning rate
learning_rate = 1

# Training model
for step in range(300000):
    # Hidden layer forward propagation
    hidden = relu(np.matmul(X, w1) + b1)
    # Out layer forward propagation
    out = sigmoid(np.matmul(hidden, w2) + b2)
    # Loss function
    loss = -np.mean(y * np.log(out) + (1 - y) * np.log(1 - out))
    # Gradient
    d2 = (out - y) / 4
    d1 = np.matmul(d2, w2.T) * (hidden != 0)
    # Gradient descent
    w2 -= learning_rate * np.matmul(hidden.T, d2)
    b2 -= learning_rate * d2.sum(0)
    w1 -= learning_rate * np.matmul(X.T, d1)
    b1 -= learning_rate * d1.sum(0)
    # Display loss
    if step % 300 == 0:
        print(f"Epoch: {step} | Loss: {loss:.8f}")

# Display result
print(out.ravel())
print(out.round(2).ravel())