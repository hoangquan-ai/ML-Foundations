import numpy as np

class OneHotEncoding:
    def __init__(self, handle_unknown="error", drop=None, dtype=np.float64):
        if handle_unknown not in ("error", "ignore"):
            raise ValueError("handle_unknown must be either 'error' or 'ignore'.")
        if drop not in (None, "first"):
            raise ValueError("drop must be either None or 'first'.")
        
        self.handle_unknown = handle_unknown
        self.drop = drop
        self.dtype = dtype

        # Attributes learned after fit
        self.categories = None
        self.n_features = None
        self.cat_to_index = []
        self.col_widths = []

    def validate_input(self, X):
        # Use dtype=object to preserve the specific data type of each column (e.g., column 0 as str, column 1 as int)
        arr = np.asarray(X, dtype=object)
        if arr.ndim != 2:
            raise ValueError(f"The input must be a 2D array (n_samples, n_features); received {arr.ndim} dimensions.")
        return arr

    def check_is_fitted(self):
        if self.categories is None:
            raise RuntimeError("OneHotEncoding has not been fitted. Please call fit(X) first.")
    
    def fit(self, X):
        """Learn the unique categorical values for each column."""
        X_arr = self.validate_input(X)
        self.n_features = X_arr.shape[1]

        self.categories = []
        self.cat_to_index = []
        self.col_widths = []

        for j in range(self.n_features):
            # Sort in ascending order, matching scikit-learn's default behavior
            unique_vals = sorted(set(X_arr[:, j]))
            cats = np.array(unique_vals, dtype=object)
            self.categories.append(cats)

            active_cats = cats[1:] if self.drop == "first" else cats
            # A hash map allows for O(1) lookup of column indices
            mapping = {cat: index for index, cat in enumerate(active_cats)}
            self.cat_to_index.append(mapping)
            self.col_widths.append(len(active_cats))

        return self

    def transform(self, X):
        """Convert categorical data into a one-hot matrix."""
        self.check_is_fitted()
        X_arr = self.validate_input(X)

        if X_arr.shape[1] != self.n_features:
            raise ValueError(f"Number of features does not match: expected {self.n_features}, got {X_arr.shape[1]}.")

        n_samples = X_arr.shape[0]
        total_cols = sum(self.col_widths)
        encoded = np.zeros((n_samples, total_cols), dtype=self.dtype)

        col_offset = 0
        for j in range(self.n_features):
            cats = self.categories[j]
            mapping = self.cat_to_index[j]
            has_dropped = self.drop == "first" and len(cats) > 0
            dropped_cat = cats[0] if has_dropped else None

            for i in range(n_samples):
                val = X_arr[i, j]
                if val in mapping:
                    encoded[i, col_offset + mapping[val]] = 1
                elif has_dropped and val == dropped_cat:
                    # Dropped categories are represented by a vector of all zeros
                    continue
                else:
                    if self.handle_unknown == "error":
                        raise ValueError(f"Found unknown value '{val}' at column {j}.")
                    # If handle_unknown == 'ignore', keep all values ​​as 0

            col_offset += self.col_widths[j]

        return encoded

    def fit_transform(self, X):
        """Combine fit and transform."""
        return self.fit(X).transform(X)

    def inverse_transform(self, X_encoded):
        """Recover the original data from a one-hot matrix."""
        self.check_is_fitted()
        enc_arr = np.asarray(X_encoded)
        total_cols = sum(self.col_widths)

        if enc_arr.ndim != 2 or enc_arr.shape[1] != total_cols:
            raise ValueError(f"The input matrix must have the shape (n_samples, {total_cols}); received {enc_arr.shape}.")

        n_samples = enc_arr.shape[0]
        decoded = np.empty((n_samples, self.n_features), dtype=object)

        col_offset = 0
        for j in range(self.n_features):
            width = self.col_widths[j]
            cats = self.categories[j]
            active_cats = cats[1:] if self.drop == "first" else cats
            block = enc_arr[:, col_offset : col_offset + width]

            for i in range(n_samples):
                row = block[i]
                if width == 0 or not np.any(row):
                    # All 0 -> returns the dropped category (if drop='first'), otherwise returns None (unknown)
                    decoded[i, j] = cats[0] if (self.drop == "first" and len(cats) > 0) else None
                else:
                    decoded[i, j] = active_cats[int(np.argmax(row))]

            col_offset += width

        return decoded

    def get_feature_names_out(self, input_features = None):
        self.check_is_fitted()
        if input_features is None:
            input_features = [f"x{j}" for j in range(self.n_features)]
        elif len(input_features) != self.n_features:
            raise ValueError("The length of input_features must equal the number of features present during fitting.")

        names = []
        for feat_name, cats in zip(input_features, self.categories):
            active_cats = cats[1:] if self.drop == "first" else cats
            for cat in active_cats:
                names.append(f"{feat_name}_{cat}")
        return np.array(names, dtype=object)