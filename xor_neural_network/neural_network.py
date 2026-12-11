import numpy as np

class NeuralNetwork:
    def __init__(self, input_size=2, hidden_size=2, output_size=1, learning_rate=0.1, epochs=2401, threshold=0.5, random_state=38):
        # Hyperparameters
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.threshold = threshold
        self.random_state = random_state
        # Algorithm parameter
        self.w1 = None
        self.b1 = None
        self.w2 = None
        self.b2 = None
        # Algorithm information
        self.loss_history = []

    def initialize_weights(self):
        rng = np.random.default_rng(self.random_state)
        self.w1 = rng.normal(size=(self.input_size, self.hidden_size))
        self.b1 = np.zeros(self.hidden_size)
        self.w2 = rng.normal(size=(self.hidden_size, self.output_size))
        self.b2 = np.zeros(self.output_size)

    # Activation function
    @staticmethod
    def relu(z):
        return np.maximum(0, z)

    @staticmethod
    def sigmoid(z):
        return 1 / (1 + np.exp(-z))

    # Forward propagation
    def forward_propagation(self, x):
        self.z1 = np.matmul(x, self.w1) + self.b1
        self.hidden = self.relu(self.z1)
        self.z2 = np.matmul(self.hidden, self.w2) + self.b2
        self.out = self.sigmoid(self.z2)
        return self.out

    # Binary Cross Entropy
    def compute_loss(self, y, out):
        epsilon = 1e-15
        out = np.clip(out, epsilon, 1 - epsilon)
        loss = -np.mean(y * np.log(out) + (1 - y) * np.log(1 - out))
        return loss

    # Backpropagation
    def backward(self, x, y):
        m = x.shape[0]
        # Output layer gradient (sigmoid grad)
        d2 = (self.out - y) / m
        # Hidden layer gradient
        d1 = np.matmul(d2, self.w2.T) * (self.z1 > 0) # (self.hidden != 0)
        # Weights and bias gradient
        dw2 = np.matmul(self.hidden.T, d2)
        db2 = np.sum(d2, axis=0)
        dw1 = np.matmul(x.T, d1)
        db1 = np.sum(d1, axis=0)
        return dw1, dw2, db1, db2

    # Update parameters
    def update_weights(self, gradients):
        dw1, dw2, db1, db2 = gradients

        self.w1 -= self.learning_rate * dw1
        self.b1 -= self.learning_rate * db1
        self.w2 -= self.learning_rate * dw2
        self.b2 -= self.learning_rate * db2

    # Training
    def train(self, x, y, verbose=True):
        for epoch in range(self.epochs):
            # Forward propagation
            out = self.forward_propagation(x)
            # Loss compute
            loss = self.compute_loss(y, out)
            self.loss_history.append(loss)
            # Backward
            gradients = self.backward(x, y)
            # Update weights
            self.update_weights(gradients)
            if verbose and epoch % 300 == 0:
                print(f"Epoch {epoch:4d} | Loss: {loss:.8f}")

    # Fit
    def fit(self, x, y):
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float).reshape(-1, self.output_size)
        if x.ndim != 2 or x.shape[1] != self.input_size:
            raise ValueError("Invalid input shape")
        if len(x) != len(y):
            raise ValueError("X and y must have the same number of samples")
        self.initialize_weights()
        self.train(x, y)
        return self

    # Predict probability
    def predict_proba(self, x):
        x = np.asarray(x, dtype=float)
        return self.forward_propagation(x)

    # Predict class
    def predict(self, x):
        probabilities = self.predict_proba(x)
        return (probabilities >= self.threshold).astype(int)