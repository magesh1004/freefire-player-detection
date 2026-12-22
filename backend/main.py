
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

# Project paths
BASE_DIR = Path(__file__).resolve().parents[1]
MODEL_DIR = BASE_DIR / "models"

MODEL_PATH = MODEL_DIR / "random_forest_model.pkl"
FEATURES_PATH = MODEL_DIR / "feature_names.pkl"
DB_PATH = BASE_DIR / "prediction_history.db"

EXPECTED_FEATURES = [
    "Total match count",
    "Booyah count",
    "Total kill count",
    "Total elimination",
    "Win rate",
    "Headshot rate",
    "Kd ratio",
]

# FastAPI application
app = FastAPI(
    title="Free Fire Player Detection API",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:8501",
        "http://127.0.0.1:8501"
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

model = None
feature_names = None


# Input validation
class PlayerInput(BaseModel):
    player_name: str = Field(
        default="Anonymous player",
        min_length=1,
        max_length=80
    )

    player_id: Optional[str] = Field(
        default=None,
        max_length=40
    )

    total_match_count: float = Field(ge=0)
    booyah_count: float = Field(ge=0)
    total_kill_count: float = Field(ge=0)
    total_elimination: float = Field(ge=0)

    win_rate: float = Field(ge=0, le=100)
    headshot_rate: float = Field(ge=0, le=100)
    kd_ratio: float = Field(ge=0)


# Database connection
def get_connection():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


# Create database table
def initialize_database():
    with get_connection() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS prediction_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                player_name TEXT NOT NULL,
                player_id TEXT,
                prediction TEXT NOT NULL,
                predicted_class INTEGER NOT NULL,
                model_probability REAL,
                input_data TEXT NOT NULL
            )
        """)
        conn.commit()


# Load trained model and feature names
@app.on_event("startup")
def load_artifacts():
    global model, feature_names

    missing = [
        path.name
        for path in [MODEL_PATH, FEATURES_PATH]
        if not path.exists()
    ]

    if missing:
        raise RuntimeError(
            "Missing model files in the models folder: "
            + ", ".join(missing)
        )

    model = joblib.load(MODEL_PATH)
    feature_names = list(joblib.load(FEATURES_PATH))

    if feature_names != EXPECTED_FEATURES:
        raise RuntimeError(
            f"Feature order mismatch. "
            f"Expected: {EXPECTED_FEATURES}, "
            f"Received: {feature_names}"
        )

    initialize_database()

    print("Random Forest model loaded successfully!")
    print("Feature names verified successfully!")


# Health check
@app.get("/health")
def health():
    return {
        "status": "ok",
        "model_loaded": model is not None
    }


# Make prediction
@app.post("/predict")
def predict_player(player: PlayerInput):

    if model is None:
        raise HTTPException(
            status_code=503,
            detail="Model is not loaded."
        )

    if player.booyah_count > player.total_match_count:
        raise HTTPException(
            status_code=400,
            detail="Booyah count cannot exceed total match count."
        )

    values = {
        "Total match count": player.total_match_count,
        "Booyah count": player.booyah_count,
        "Total kill count": player.total_kill_count,
        "Total elimination": player.total_elimination,
        "Win rate": player.win_rate,
        "Headshot rate": player.headshot_rate,
        "Kd ratio": player.kd_ratio,
    }

    # Create input DataFrame in training feature order
    input_df = pd.DataFrame(
        [[values[name] for name in feature_names]],
        columns=feature_names
    )

    # Predict class
    predicted_class = int(model.predict(input_df)[0])

    prediction = (
        "Suspicious"
        if predicted_class == 1
        else "Normal"
    )

    # Get predicted-class probability
    probability = None

    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(input_df)[0]
        classes = list(model.classes_)

        if predicted_class in classes:
            probability = float(
                probabilities[classes.index(predicted_class)]
            )

    # Save prediction in SQLite
    created_at = datetime.now(
        timezone.utc
    ).astimezone().isoformat(timespec="seconds")

    with get_connection() as conn:
        cursor = conn.execute(
            """
            INSERT INTO prediction_history (
                created_at,
                player_name,
                player_id,
                prediction,
                predicted_class,
                model_probability,
                input_data
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                created_at,
                player.player_name.strip(),
                player.player_id,
                prediction,
                predicted_class,
                probability,
                json.dumps(values),
            ),
        )

        record_id = cursor.lastrowid
        conn.commit()

    return {
        "id": record_id,
        "created_at": created_at,
        "player_name": player.player_name.strip(),
        "player_id": player.player_id,
        "prediction": prediction,
        "predicted_class": predicted_class,
        "model_probability": probability,
        "input_data": values,
    }


# Get prediction history
@app.get("/history")
def get_history(
    prediction: Optional[str] = Query(
        default=None,
        pattern="^(Normal|Suspicious)$"
    ),
    search: Optional[str] = Query(
        default=None,
        max_length=80
    ),
    limit: int = Query(
        default=100,
        ge=1,
        le=500
    ),
):

    sql = """
        SELECT * FROM prediction_history
        WHERE 1=1
    """

    params = []

    if prediction:
        sql += " AND prediction = ?"
        params.append(prediction)

    if search:
        sql += """
            AND (
                player_name LIKE ?
                OR player_id LIKE ?
            )
        """
        params.extend([
            f"%{search}%",
            f"%{search}%"
        ])

    sql += " ORDER BY id DESC LIMIT ?"
    params.append(limit)

    with get_connection() as conn:
        rows = conn.execute(sql, params).fetchall()

    results = []

    for row in rows:
        item = dict(row)
        item["input_data"] = json.loads(item["input_data"])
        results.append(item)

    return {
        "count": len(results),
        "history": results
    }


# Get one history record
@app.get("/history/{record_id}")
def get_history_record(record_id: int):

    with get_connection() as conn:
        row = conn.execute(
            """
            SELECT * FROM prediction_history
            WHERE id = ?
            """,
            (record_id,)
        ).fetchone()

    if row is None:
        raise HTTPException(
            status_code=404,
            detail="History record not found."
        )

    item = dict(row)
    item["input_data"] = json.loads(item["input_data"])

    return item


# Delete one history record
@app.delete("/history/{record_id}")
def delete_history_record(record_id: int):

    with get_connection() as conn:
        cursor = conn.execute(
            """
            DELETE FROM prediction_history
            WHERE id = ?
            """,
            (record_id,)
        )
        conn.commit()

    if cursor.rowcount == 0:
        raise HTTPException(
            status_code=404,
            detail="History record not found."
        )

    return {
        "message": f"History record {record_id} deleted."
    }
