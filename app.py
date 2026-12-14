import joblib
import numpy as np
from fastapi import FastAPI
from pydantic import BaseModel

# Inisialisasi aplikasi FastAPI
app = FastAPI(title="API Prediksi Model AI - Sesi 14")

# Memuat model yang sudah disimpan
model = joblib.load("model_kanker.joblib")

# Skema input data (30 fitur numerik)
class InputData(BaseModel):
    features: list[float]

@app.get("/")
def home():
    return {"status": "Model AI siap digunakan"}

@app.post("/predict")
def predict(data: InputData):
    # Mengubah input list menjadi array 2D untuk inference
    input_array = np.array(data.features).reshape(1, -1)
    prediction = model.predict(input_array)[0]
    probability = model.predict_proba(input_array).max()

    label = "Benign (Jinak)" if prediction == 1 else "Malignant (Ganas)"

    return {
        "prediksi_kelas": int(prediction),
        "diagnosis": label,
        "tingkat_keyakinan": round(float(probability), 4)
    }
