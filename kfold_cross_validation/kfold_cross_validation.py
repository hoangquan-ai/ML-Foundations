import numpy as np

def kfold_split(x, y, k=5, shuffle=True, random_state=None):
    n_samples = len(x)

    # Create indices
    indices = np.arange(n_samples)

    # Shuffle indices
    if shuffle:
        rng = np.random.default_rng(random_state)
        rng.shuffle(indices)

    # Split indices to k folds
    folds = np.array_split(indices, k)

    # Loop folds
    for i in range(k):
        # Validation indices
        val_indices = folds[i]

        # Training indices: all remaining folds
        train_indices = np.concatenate([folds[j] for j in range(k) if j != i])

        # Train data
        x_train = x[train_indices]
        y_train = y[train_indices]

        # Validation data
        x_val = x[val_indices]
        y_val = y[val_indices]

        yield x_train, y_train, x_val, y_val

def accuracy_score(y, y_pred):
    return np.mean(y == y_pred)

def cross_val_score(model, x, y, k=5):
    scores = []
    for x_train, y_train, x_val, y_val in kfold_split(x, y, k=k):
        # Train model
        model.fit(x_train, y_train)

        # Predict validation set
        y_pred = model.predict(x_val)

        # Evaluation
        score = accuracy_score(y_val, y_pred)
        scores.append(score)

    return np.array(scores)