import numpy as np
from itertools import combinations_with_replacement
from linear_regression import LinearRegression

class PolynomialFeatures:
    """Generate polynomial features up to the specified `degree` (including cross-products such as x1*x2, etc.)."""

    def __init__(self, degree=2):
        if degree < 1:
            raise ValueError("degree must be >= 1")
        self.degree = degree
        self.combinations = None
        self.n_input_features = None

    def fit(self, x):
        self.n_input_features = x.shape[1]
        # Example 2 feature, degree = 2: (0,), (1,), (0,0), (1,0), (1,1)
        #                           -> x1, x2, x1^2, x1*x2, x2^2
        self.combinations = [
            c
            for d in range(1, self.degree + 1)
            for c in combinations_with_replacement(range(self.n_input_features), d)
        ]
        return self

    def transform(self, x):
        if x.shape[1] != self.n_input_features:
            raise ValueError("x has wrong number of features")
        return np.column_stack([np.prod(x[:, list(c)], axis=1) for c in self.combinations])

    def fit_transform(self, x):
        return self.fit(x).transform(x)

class PolynomialRegression(LinearRegression):
    def __init__(self, degree=2, scale=True, **kwargs):
        super().__init__(**kwargs)
        self.degree = degree
        self.scale = scale
        self.poly = PolynomialFeatures(degree=degree)
        self.mean = None
        self.std = None

    def _to_2d(self, x, fitting=False):
        x = np.asarray(x, dtype=float)
        if x.ndim == 1:
            # During fitting, a 1D array is interpreted as a single feature with multiple samples.
            if fitting or self.poly.n_input_features == 1:
                x = x.reshape(-1, 1)
            else:
                x = x.reshape(1, -1)
        return x

    def _expand(self, x, fitting=False):
        x = self._to_2d(x, fitting)
        x_poly = self.poly.fit_transform(x) if fitting else self.poly.transform(x)
        if self.scale:
            if fitting:
                self.mean_ = x_poly.mean(axis=0)
                self.std_ = x_poly.std(axis=0)
                self.std_[self.std_ == 0] = 1.0  # avoid divide to 0
            x_poly = (x_poly - self.mean_) / self.std_
        return x_poly

    def fit(self, x, y):
        x_poly = self._expand(x, fitting=True)
        self.loss_history = []
        return super().fit(x_poly, y)

    def predict(self, x):
        x_poly = self._expand(x)
        return self.forward_propagation(x_poly)