import base64
import sqlite3
from datetime import datetime
import cv2
import numpy as np
from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from backend.pose_analyzer import KinePoseAnalyzer

app = FastAPI(title="KinéIA - Assistant de Rééducation")
app.mount("/static", StaticFiles(directory="static"), name="static")

analyzer = KinePoseAnalyzer(
    yolo_path="models/yolov8n-pose.pt",
    tf_model_path="models/kine_classifier.keras",
    scaler_path="models/scaler.json",
)


def init_db():
    with sqlite3.connect("kine_history.db") as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS sessions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                date TEXT NOT NULL,
                exercise_id TEXT NOT NULL,
                exercise_name TEXT NOT NULL,
                duration_sec INTEGER NOT NULL,
                score REAL NOT NULL,
                status TEXT NOT NULL,
                positives TEXT NOT NULL,
                reasons TEXT NOT NULL,
                recommendations TEXT NOT NULL
            )
        """)


init_db()


class FrameRequest(BaseModel):
    image: str
    exercise_id: str


class SessionSaveRequest(BaseModel):
    exercise_id: str
    exercise_name: str
    duration_sec: int
    score: float
    status: str
    positives: str
    reasons: str
    recommendations: str


@app.get("/")
def read_index():
    return FileResponse("static/index.html")


@app.post("/api/analyze-frame")
def analyze_frame(req: FrameRequest):
    _, encoded = req.image.split(",", 1) if "," in req.image else ("", req.image)
    img_bytes = base64.b64decode(encoded)
    np_arr = np.frombuffer(img_bytes, np.uint8)
    frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

    annotated, metrics = analyzer.analyze_frame(frame, req.exercise_id)
    _, buffer = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 75])
    annotated_b64 = "data:image/jpeg;base64," + base64.b64encode(buffer).decode("utf-8")

    return {"annotated_image": annotated_b64, "metrics": metrics}


@app.post("/api/sessions")
def save_session(session: SessionSaveRequest):
    now = datetime.now().strftime("%d/%m/%Y à %H:%M")
    with sqlite3.connect("kine_history.db") as conn:
        cur = conn.execute(
            """INSERT INTO sessions
               (date, exercise_id, exercise_name, duration_sec, score, status, positives, reasons, recommendations)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                now,
                session.exercise_id,
                session.exercise_name,
                session.duration_sec,
                session.score,
                session.status,
                session.positives,
                session.reasons,
                session.recommendations,
            ),
        )
        return {"id": cur.lastrowid, "date": now}


@app.get("/api/sessions")
def get_sessions():
    with sqlite3.connect("kine_history.db") as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute("SELECT * FROM sessions ORDER BY id DESC").fetchall()
        return [dict(r) for r in rows]