import numpy as np
from sklearn.datasets import load_iris
from sklearn.linear_model import LinearRegression, LogisticRegression
from kfold_cross_validation import cross_val_score

# Load dataset
x, y = load_iris(return_X_y=True)

# Initialize model
model = LogisticRegression(max_iter=1000)

# Run 5-fold cross validation
scores = cross_val_score(
    model,
    x,
    y,
    k=5
)

print("Fold scores: ", scores)
print("Mean accuracy: ", scores.mean())
print("Std: ", scores.std())