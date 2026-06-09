# 🌸 Iris Flower Prediction API

Web Service untuk memprediksi jenis bunga **Iris** menggunakan model Machine Learning (Random Forest) yang di-deploy dengan **FastAPI**.

---

## 📁 Struktur File

```
iris_api/
├── model.pkl        # Model ML yang sudah dilatih (Random Forest)
├── predictor.py     # Modul preprocessing & inferensi
├── main.py          # Web Service API (FastAPI)
└── README.md        # Dokumentasi ini
```

---

## ⚙️ Instalasi Dependensi

Jalankan perintah berikut di terminal:

```bash
pip install fastapi uvicorn scikit-learn joblib numpy
```

---

## ▶️ Cara Menjalankan Server

```bash
uvicorn main:app --reload
```

Server akan berjalan di: `http://127.0.0.1:8000`

Untuk dokumentasi interaktif, buka: `http://127.0.0.1:8000/docs`

---

## 📤 Contoh Request (POST /predict)

**URL:** `http://127.0.0.1:8000/predict`  
**Method:** `POST`  
**Content-Type:** `application/json`

### Body JSON:

```json
{
  "sepal_length": 5.1,
  "sepal_width": 3.5,
  "petal_length": 1.4,
  "petal_width": 0.2
}
```

### Keterangan Field:

| Field | Deskripsi | Tipe | Contoh |
|---|---|---|---|
| `sepal_length` | Panjang kelopak luar (cm) | float | 5.1 |
| `sepal_width` | Lebar kelopak luar (cm) | float | 3.5 |
| `petal_length` | Panjang mahkota bunga (cm) | float | 1.4 |
| `petal_width` | Lebar mahkota bunga (cm) | float | 0.2 |

---

## 📥 Contoh Response

### ✅ Prediksi Sukses

```json
{
  "status": "success",
  "prediction": 0,
  "label": "Iris Setosa",
  "confidence": "100.0%",
  "input_received": {
    "sepal_length": 5.1,
    "sepal_width": 3.5,
    "petal_length": 1.4,
    "petal_width": 0.2
  }
}
```

### ❌ Response Error (Input Salah Tipe)

```json
{
  "detail": "Field 'sepal_length' harus berupa angka (int/float), bukan 'str'. Contoh nilai yang benar: 5.1"
}
```

### ❌ Response Error (Field Tidak Lengkap)

```json
{
  "detail": "Field 'petal_width' tidak ditemukan dalam input. Field yang dibutuhkan: ['sepal_length', 'sepal_width', 'petal_length', 'petal_width']"
}
```

---

## 🌸 Label Prediksi

| Nilai | Nama Bunga |
|---|---|
| `0` | Iris Setosa |
| `1` | Iris Versicolor |
| `2` | Iris Virginica |

---

## 🧪 Uji dengan curl

```bash
curl -X POST "http://127.0.0.1:8000/predict" \
     -H "Content-Type: application/json" \
     -d '{"sepal_length": 5.1, "sepal_width": 3.5, "petal_length": 1.4, "petal_width": 0.2}'
```

---

## 👨‍💻 Teknologi yang Digunakan

- **FastAPI** — Web framework untuk membuat API
- **scikit-learn** — Library Machine Learning (Random Forest)
- **joblib** — Untuk menyimpan dan memuat model .pkl
- **Pydantic** — Validasi input data otomatis
- **uvicorn** — ASGI server untuk menjalankan FastAPI
