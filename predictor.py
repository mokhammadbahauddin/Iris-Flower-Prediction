import joblib
import numpy as np
import os

# ============================================================
# KONFIGURASI
# ============================================================
MODEL_PATH = os.path.join(os.path.dirname(__file__), 'model.pkl')

LABEL_MAP = {
    0: "Iris Setosa",
    1: "Iris Versicolor",
    2: "Iris Virginica"
}

REQUIRED_FIELDS = ['sepal_length', 'sepal_width', 'petal_length', 'petal_width']

# ============================================================
# LOAD MODEL
# ============================================================
def load_model(path: str = MODEL_PATH):
    """Memuat model biner dari file .pkl"""
    try:
        model = joblib.load(path)
        return model
    except FileNotFoundError:
        raise FileNotFoundError(f"Model tidak ditemukan di path: {path}")
    except Exception as e:
        raise RuntimeError(f"Gagal memuat model: {str(e)}")


# ============================================================
# PREPROCESSING
# ============================================================
def preprocess_input(data: dict) -> np.ndarray:
    """
    Validasi dan konversi data JSON dari user menjadi array numerik.
    - Mengecek semua field wajib tersedia
    - Mengecek tipe data harus numerik
    """
    # Cek field wajib
    for field in REQUIRED_FIELDS:
        if field not in data:
            raise ValueError(f"Field '{field}' tidak ditemukan dalam input. "
                             f"Field yang dibutuhkan: {REQUIRED_FIELDS}")

    # Cek tipe data
    for field in REQUIRED_FIELDS:
        if not isinstance(data[field], (int, float)):
            raise TypeError(
                f"Field '{field}' harus berupa angka (int/float), "
                f"bukan '{type(data[field]).__name__}'. "
                f"Contoh nilai yang benar: 5.1"
            )

    # Susun array sesuai urutan fitur model
    features = np.array([[
        data['sepal_length'],
        data['sepal_width'],
        data['petal_length'],
        data['petal_width']
    ]])

    return features


# ============================================================
# PREDIKSI
# ============================================================

# Load model sekali saat modul diimpor (efisiensi)
MODEL = load_model()


def predict(data: dict) -> dict:
    """
    Fungsi utama prediksi.
    Menerima dict dari JSON request, mengembalikan hasil prediksi.
    """
    try:
        # 1. Preprocessing & validasi input
        processed = preprocess_input(data)

        # 2. Prediksi
        prediction_index = int(MODEL.predict(processed)[0])
        probabilities = MODEL.predict_proba(processed)[0]
        confidence = round(float(probabilities[prediction_index]) * 100, 2)

        # 3. Kembalikan hasil
        return {
            "status": "success",
            "prediction": prediction_index,
            "label": LABEL_MAP[prediction_index],
            "confidence": f"{confidence}%",
            "input_received": data
        }

    except (ValueError, TypeError) as e:
        # Error karena input salah dari user
        return {
            "status": "error",
            "message": str(e)
        }
    except Exception as e:
        # Error tidak terduga
        return {
            "status": "error",
            "message": f"Terjadi kesalahan internal: {str(e)}"
        }
