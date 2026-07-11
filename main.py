"""
FastAPI service for the hotel booking cancellation model.

يتوقع وجود 3 ملفات في نفس الفولدر (ناتجة من النوتبوك):
- hotel_cancellation_model.pkl
- model_columns.pkl
- model_threshold.pkl
"""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import Optional
import pandas as pd
import joblib
import os

# ---------------------------------------------------------------------------
# تحميل الموديل والملفات المساعدة مرة واحدة عند تشغيل السيرفر
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(BASE_DIR, "hotel_cancellation_model.pkl")
COLUMNS_PATH = os.path.join(BASE_DIR, "model_columns.pkl")
THRESHOLD_PATH = os.path.join(BASE_DIR, "model_threshold.pkl")

model = joblib.load(MODEL_PATH)
model_columns = joblib.load(COLUMNS_PATH)
threshold = joblib.load(THRESHOLD_PATH)

MONTHS_MAP = {
    "January": 1, "February": 2, "March": 3, "April": 4, "May": 5, "June": 6,
    "July": 7, "August": 8, "September": 9, "October": 10, "November": 11, "December": 12
}

CATEGORICAL_COLS = [
    "hotel", "meal", "market_segment", "distribution_channel",
    "reserved_room_type", "assigned_room_type",
    "deposit_type", "customer_type",
]

app = FastAPI(
    title="Hotel Booking Cancellation Prediction API",
    description="API بتتنبأ باحتمالية إلغاء حجز فندقي بناءً على تفاصيل الحجز.",
    version="1.0.0",
)


# ---------------------------------------------------------------------------
# شكل البيانات المدخلة (نفس أعمدة الداتاست الأصلي قبل أي معالجة)
# ---------------------------------------------------------------------------
class BookingInput(BaseModel):
    hotel: str = Field(..., examples=["Resort Hotel"])
    lead_time: int
    arrival_date_year: int
    arrival_date_month: str = Field(..., examples=["July"])
    arrival_date_week_number: int
    arrival_date_day_of_month: int
    stays_in_weekend_nights: int
    stays_in_week_nights: int
    adults: int
    children: Optional[int] = 0
    babies: int
    meal: str
    market_segment: str
    distribution_channel: str
    is_repeated_guest: int
    previous_cancellations: int
    previous_bookings_not_canceled: int
    reserved_room_type: str
    assigned_room_type: str
    booking_changes: int
    deposit_type: str
    days_in_waiting_list: int
    customer_type: str
    adr: float
    required_car_parking_spaces: int
    total_of_special_requests: int


class PredictionOutput(BaseModel):
    cancellation_probability: float
    will_cancel: bool
    threshold_used: float


# ---------------------------------------------------------------------------
# نفس خطوات المعالجة اللي اتعملت في النوتبوك، لكن لصف واحد جديد
# ---------------------------------------------------------------------------
def preprocess(booking: BookingInput) -> pd.DataFrame:
    data = booking.model_dump()
    df = pd.DataFrame([data])

    # children fillna + type (زي النوتبوك)
    df["children"] = df["children"].fillna(0).astype(int)

    # feature engineering
    df["total_nights"] = df["stays_in_weekend_nights"] + df["stays_in_week_nights"]
    df["room_changed"] = (df["reserved_room_type"] != df["assigned_room_type"]).astype(int)
    df.drop(columns=["stays_in_weekend_nights", "stays_in_week_nights"], inplace=True)

    # تحويل اسم الشهر لرقم
    if df["arrival_date_month"].iloc[0] not in MONTHS_MAP:
        raise HTTPException(status_code=400, detail="arrival_date_month غير صحيح، لازم يكون اسم شهر بالإنجليزي زي 'July'")
    df["arrival_date_month"] = df["arrival_date_month"].map(MONTHS_MAP)

    # one-hot encoding زي ما اتعمل في التدريب
    df = pd.get_dummies(df, columns=CATEGORICAL_COLS, drop_first=True, dtype=int)

    # محاذاة الأعمدة بالظبط زي اللي الموديل اتدرب عليها
    df = df.reindex(columns=model_columns, fill_value=0)

    return df


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------
@app.get("/")
def root():
    return {"message": "Hotel Cancellation Prediction API شغال. اتفضل روح /docs للتجربة."}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict", response_model=PredictionOutput)
def predict(booking: BookingInput):
    try:
        X = preprocess(booking)
        proba = float(model.predict_proba(X)[:, 1][0])
        will_cancel = bool(proba >= threshold)
        return PredictionOutput(
            cancellation_probability=round(proba, 4),
            will_cancel=will_cancel,
            threshold_used=threshold,
        )
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"حصل خطأ أثناء التنبؤ: {str(e)}")
