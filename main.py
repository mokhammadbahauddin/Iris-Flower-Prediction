from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from predictor import predict

# ============================================================
# INISIALISASI APLIKASI
# ============================================================
app = FastAPI(
    title="🌸 Iris Flower Prediction API",
    description="API untuk memprediksi jenis bunga Iris berdasarkan ukuran kelopak dan mahkota.",
    version="1.0.0"
)


# ============================================================
# SCHEMA INPUT (Validasi otomatis oleh FastAPI)
# ============================================================
class IrisInput(BaseModel):
    sepal_length: float  # Panjang kelopak luar (cm)
    sepal_width: float   # Lebar kelopak luar (cm)
    petal_length: float  # Panjang mahkota (cm)
    petal_width: float   # Lebar mahkota (cm)

    class Config:
        json_schema_extra = {
            "example": {
                "sepal_length": 5.1,
                "sepal_width": 3.5,
                "petal_length": 1.4,
                "petal_width": 0.2
            }
        }


# ============================================================
# ENDPOINT
# ============================================================
@app.get("/")
def root():
    """Endpoint utama untuk mengecek apakah API berjalan."""
    return {
        "message": "🌸 Iris Prediction API is running!",
        "usage": "Kirim POST request ke /predict dengan data JSON",
        "docs": "Buka /docs untuk dokumentasi interaktif"
    }


@app.post("/predict")
def predict_endpoint(data: IrisInput):
    """
    Prediksi jenis bunga Iris.

    - **sepal_length**: Panjang sepal dalam cm
    - **sepal_width**: Lebar sepal dalam cm
    - **petal_length**: Panjang petal dalam cm
    - **petal_width**: Lebar petal dalam cm
    """
    result = predict(data.dict())

    if result["status"] == "error":
        raise HTTPException(status_code=422, detail=result["message"])

    return result
