import numpy as np

class LinearRegression:
    def __init__(self, learning_rate=0.0001, iters=10000, method="gradients_descent"):
        # Hyperparameters
        self.learning_rate = learning_rate
        self.iters = iters
        self.method = method
        # Algorithm parameters
        self.weights = None
        self.bias = None
        # Algorithm information
        self.n_samples = None
        self.n_features = None
        # Loss history
        self.loss_history = []

    def initialize_weights(self):
        self.weights = np.random.randn(self.n_features)
        self.bias = 0.0

    def forward_propagation(self, x):
        y_pred = np.matmul(x, self.weights) + self.bias
        return y_pred

    def compute_loss(self, y, y_pred):
        # Mean Square Error (MSE)
        loss = np.mean((y - y_pred) ** 2)
        return loss

    def compute_gradient(self, x, y, y_pred):
        m = x.shape[0]
        error = y_pred - y
        dw = np.matmul(x.T, error) / m
        db = np.sum(error) / m
        return dw, db

    def normal_equation(self, x, y):
        # Add a column of ones to X for the bias term
        x_b = np.c_[np.ones((x.shape[0], 1)), x]
        # Calculate weights using the normal equation
        theta_best, *_ = np.linalg.lstsq(x_b, y, rcond=None)
        self.bias = theta_best[0]
        self.weights = theta_best[1:]

    def train(self, x, y):
        for epoch in range(self.iters):
            # Forward propagation
            y_pred = self.forward_propagation(x)
            # Loss history
            loss = self.compute_loss(y, y_pred)
            self.loss_history.append(loss)
            # Compute gradients
            dw, db = self.compute_gradient(x, y, y_pred)
            # Update parameters
            self.weights -= self.learning_rate * dw
            self.bias -= self.learning_rate * db

    def fit(self, x, y):
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        if x.shape[0] != y.shape[0]:
            raise ValueError("x and y must have same number of samples")
        if x.ndim != 2:
            raise ValueError("x must be a 2D array")
        if x.shape[0] == 0 or x.shape[1] == 0:
            raise ValueError("x must not be empty")
        if not np.all(np.isfinite(x)) or not np.all(np.isfinite(y)):
            raise ValueError("x and y must contain finite values")
        if not np.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("Learning rate must be positive")
        if self.iters <= 0:
            raise ValueError("iters must be positive")
        self.n_samples, self.n_features = x.shape
        # Initialize parameters
        self.initialize_weights()
        # Fit the model using the specified method
        if self.method == "gradients_descent":
            # Using gradients descent
            self.train(x, y)
        elif self.method == "normal_equation":
            # Using normal equation
            self.normal_equation(x, y)
        else:
            raise ValueError("Invalid method. Choose 'gradients_descent' or 'normal_equation'.")
        return self

    def predict(self, x):
        x = np.asarray(x, dtype=float)
        if x.ndim == 1:
            if self.n_features == 1:
                x = x.reshape(-1, 1)
            else:
                x = x.reshape(1, -1)
        if x.shape[1] != self.n_features:
            raise ValueError("x must have the same number of features as the training data")
        y_pred = self.forward_propagation(x)
        return y_pred

    @staticmethod
    def mse(y, y_pred):
        return np.mean((y - y_pred) ** 2)

    @staticmethod
    def rmse(y, y_pred):
        return np.sqrt(np.mean((y - y_pred) ** 2))

    @staticmethod
    def mae(y, y_pred):
        return np.mean(np.abs(y - y_pred))

    @staticmethod
    def r2_score(y, y_pred):
        ss_res = np.sum((y - y_pred) ** 2)
        ss_tot = np.sum((y - np.mean(y)) ** 2)
        if ss_tot == 0:
            return 1.0 if ss_res == 0 else 0.0
        return 1 - (ss_res / ss_tot)

    @staticmethod
    def huber_loss(y, y_pred, delta=1.0):
        error = np.abs(y - y_pred)
        loss = np.where(error <= delta, 0.5 * (error ** 2), delta * (error - 0.5 * delta))
        return np.mean(loss)

    def model_information(self):
        return {
            "weights": self.weights,
            "bias": self.bias,
            "samples": self.n_samples,
            "features": self.n_features
        }



