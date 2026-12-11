import time
import numpy as np
from sklearn.preprocessing import OneHotEncoder as SklearnOneHotEncoder
from one_hot_encoding import OneHotEncoding

X_train = [
    ["Red", "S"],
    ["Blue", "M"],
    ["Yellow", "L"],
    ["Red", "M"],
]
X_test = [
    ["Red", "XL"],      # 'XL' is an unknown category
    ["Purple", "S"],    # 'Purple' is an unknown category
]

# --- 1. Compare basic encoding, feature names, and inverse transform ---
my_ohe = OneHotEncoding()
sk_ohe = SklearnOneHotEncoder(sparse_output=False)

my_out = my_ohe.fit_transform(X_train)
sk_out = sk_ohe.fit_transform(X_train)

print("Encoded matrix matches:", np.array_equal(my_out, sk_out))
print(
    "Feature names match   :",
    np.array_equal(
        my_ohe.get_feature_names_out(["color", "size"]),
        sk_ohe.get_feature_names_out(["color", "size"]),
    ),
)
print(
    "Inverse transform match:",
    np.array_equal(
        my_ohe.inverse_transform(my_out),
        sk_ohe.inverse_transform(sk_out),
    ),
)

# --- 2. Compare handle_unknown='ignore' ---
my_ign = OneHotEncoding(handle_unknown="ignore").fit(X_train)
sk_ign = SklearnOneHotEncoder(handle_unknown="ignore", sparse_output=False).fit(X_train)

print(
    "handle_unknown='ignore' matches:",
    np.array_equal(my_ign.transform(X_test), sk_ign.transform(X_test)),
)

# --- 3. Compare drop='first' ---
my_drop = OneHotEncoding(drop="first")
sk_drop = SklearnOneHotEncoder(drop="first", sparse_output=False)

print(
    "drop='first' matches:",
    np.array_equal(my_drop.fit_transform(X_train), sk_drop.fit_transform(X_train)),
)

# --- 4. Benchmark runtime and memory usage on a large dataset ---
rng = np.random.default_rng(42)
X_large = rng.integers(0, 500, size=(50_000, 5)).astype(str)

t0 = time.perf_counter()
my_large = OneHotEncoding().fit_transform(X_large)
t_my = time.perf_counter() - t0

t0 = time.perf_counter()
sk_dense = SklearnOneHotEncoder(sparse_output=False).fit_transform(X_large)
t_sk_dense = time.perf_counter() - t0

t0 = time.perf_counter()
sk_sparse = SklearnOneHotEncoder(sparse_output=True).fit_transform(X_large)
t_sk_sparse = time.perf_counter() - t0

sparse_bytes = sk_sparse.data.nbytes + sk_sparse.indices.nbytes + sk_sparse.indptr.nbytes

print("\n--- Benchmark (50,000 rows x 5 features x 500 categories) ---")
print(f"From scratch (dense) : {t_my:.3f}s | RAM: {my_large.nbytes / 1e6:.1f} MB")
print(f"Sklearn (dense)      : {t_sk_dense:.3f}s | RAM: {sk_dense.nbytes / 1e6:.1f} MB")
print(f"Sklearn (sparse CSR) : {t_sk_sparse:.3f}s | RAM: {sparse_bytes / 1e6:.1f} MB")