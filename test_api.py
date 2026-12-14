import requests
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split

BASE_URL = "http://127.0.0.1:8000"

# 1. Pengujian endpoint root (GET /)
print("=== Uji Endpoint GET / ===")
res_home = requests.get(f"{BASE_URL}/")
print(f"Status Code : {res_home.status_code}")
print(f"Response    : {res_home.json()}\n")

# 2. Mengambil sampel dari data uji
data = load_breast_cancer()
_, X_test, _, y_test = train_test_split(
    data.data, data.target, test_size=0.2, random_state=42
)

# Ambil 2 sampel uji 
idx_benign = next(i for i, y in enumerate(y_test) if y == 1)
idx_malignant = next(i for i, y in enumerate(y_test) if y == 0)

for nama_uji, idx in [("Sampel Uji 1 (Aktual: Benign)", idx_benign), ("Sampel Uji 2 (Aktual: Malignant)", idx_malignant)]:
    payload = {"features": X_test[idx].tolist()}
    res_pred = requests.post(f"{BASE_URL}/predict", json=payload)

    print(f"=== Uji Endpoint POST /predict - {nama_uji} ===")
    print(f"Status Code : {res_pred.status_code}")
    print(f"Response    : {res_pred.json()}\n")
