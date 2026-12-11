import numpy as np

class LogisticRegression:
    def __init__(self, learning_rate=0.0001, iters=10000, threshold=0.5, _lambda=0.0):
        # Hyperparameters
        self.learning_rate = learning_rate
        self.iters = iters
        self.threshold = threshold
        self._lambda = _lambda
        # Algorithm parameter
        self.weights = None
        self.bias = None
        # Algorithm information
        self.n_samples = None
        self.n_features = None
        # Loss history
        self.loss_history = []

    @staticmethod
    def sigmoid(z):
        return 1 / (1 + np.exp(-z))

    def initialize_weights(self):
        self.weights = np.random.randn(self.n_features)
        self.bias = 0.0

    def forward_propagation(self, x):
        z = np.matmul(x, self.weights) + self.bias
        y_pred = LogisticRegression.sigmoid(z)
        return y_pred

    def compute_loss(self, y, y_pred):
        epsilon = 1e-15
        y_pred = np.clip(y_pred, epsilon, 1 - epsilon)
        # Binary Cross Entropy loss function
        loss = -np.mean(y * np.log(y_pred) + (1 - y) * np.log(1 - y_pred))
        # L2 regularization
        l2 = (self._lambda / (2 * self.n_samples)) * np.sum(self.weights ** 2)
        return loss + l2

    def compute_gradient(self, x, y, y_pred):
        m = x.shape[0]
        error = y_pred - y
        dw = (np.matmul(x.T, (error / m))) + ((self._lambda/self.n_samples) * self.weights)
        db = np.mean(error)
        return dw, db

    def train(self, x, y):
        for epoch in range(self.iters):
            # Forward propagation
            y_pred = self.forward_propagation(x)
            # Loss
            loss = self.compute_loss(y, y_pred)
            self.loss_history.append(loss)
            # Update parameters
            dw, db = self.compute_gradient(x, y, y_pred)
            self.weights -= self.learning_rate * dw
            self.bias -= self.learning_rate * db

    def fit(self, x, y):
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        # Validation input
        if x.shape[0] != y.shape[0]:
            raise ValueError("x and y must have same number of samples")
        if x.ndim != 2:
            raise ValueError("x must be a 2D array")
        if x.shape[0] == 0 or x.shape[1] == 0:
            raise ValueError("x must not be empty")
        if not np.all(np.isfinite(x)) or not np.all(np.isfinite(y)):
            raise ValueError("x and y must contain finite values")
        if not np.all(np.isin(y, [0, 1])):
            raise ValueError("Labels must be 0 or 1")
        if not np.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("Learning rate must be positive")
        if self.iters <= 0:
            raise ValueError("n_iters must be positive")
        if not 0 < self.threshold < 1:
            raise ValueError("Threshold must be between 0 and 1")
        if self._lambda < 0:
            raise ValueError("_lambda must be non-negative")
        self.n_samples, self.n_features = x.shape
        # Initialize weights
        self.initialize_weights()
        # Train model
        self.train(x, y)
        return self

    def predict_proba(self, x):
        if self.weights is None:
            raise ValueError("Model has not been trained yet")
        x = np.asarray(x, dtype=float)
        if x.ndim == 1:
            if self.n_features == 1:
                x = x.reshape(-1, 1)
            else:
                x = x.reshape(1, -1)
        if x.shape[1] != self.n_features:
            raise ValueError("x and y must have same number of samples")
        return self.forward_propagation(x)

    def predict(self, x):
        pred = self.predict_proba(x)
        return (pred >= self.threshold).astype(int)

    @staticmethod
    def accuracy(y, y_pred):
        return np.mean(y == y_pred)

    @staticmethod
    def precision(y, y_pred):
        true_positive = np.sum((y == 1) & (y_pred == 1))
        false_positive = np.sum((y == 0) & (y_pred == 1))
        return true_positive / (true_positive + false_positive) if true_positive + false_positive > 0 else 0.0

    @staticmethod
    def recall(y, y_pred):
        true_positive = np.sum((y == 1) & (y_pred == 1))
        false_negative = np.sum((y == 1) & (y_pred == 0))
        return true_positive / (true_positive + false_negative) if true_positive + false_negative > 0 else 0.0

    @staticmethod
    def f1_score(y, y_pred):
        p = LogisticRegression.precision(y, y_pred)
        r = LogisticRegression.recall(y, y_pred)
        return 2 * p * r / (p + r) if p + r > 0 else 0.0

    @staticmethod
    def false_positive_rate(y, y_pred):
        false_positive = np.sum((y == 0) & (y_pred == 1))
        true_negative = np.sum((y == 0) & (y_pred == 0))
        return false_positive / (true_negative + false_positive) if true_negative + false_positive > 0 else 0.0

    @staticmethod
    def true_positive_rate(y, y_pred):
        return LogisticRegression.recall(y, y_pred)

    @staticmethod
    def confusion_matrix(y, y_pred):
        # True Negative
        true_negative = np.sum((y == 0) & (y_pred == 0))
        # False Positive
        false_positive = np.sum((y == 0) & (y_pred == 1))
        # False Negative
        false_negative = np.sum((y == 1) & (y_pred == 0))
        # True Positive
        true_positive = np.sum((y == 1) & (y_pred == 1))
        return np.array([[true_negative, false_positive], [false_negative, true_positive]])

    def model_information(self):
        return {
            "weights": self.weights,
            "bias": self.bias,
            "samples": self.n_samples,
            "features": self.n_features
        }