"""Local FastAPI app. Audio and drawing data are processed in memory."""
from contextlib import closing
from functools import lru_cache
import io
import json
import os
from pathlib import Path
import sqlite3
from threading import Lock
from time import perf_counter
from uuid import UUID

from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.staticfiles import StaticFiles
import numpy as np
from PIL import Image
from pydantic import BaseModel, Field
import torch

from dialogue import new_state, respond

ROOT = Path(__file__).resolve().parent
DB = ROOT / "demo.sqlite3"
SPEECH = Path(os.getenv("VOX_MODEL", ROOT / "speech-model"))
app = FastAPI(title="VoxDesk")
torch.set_num_threads(2)
cnn = torch.jit.load(str(ROOT / "digits.pt"), map_location="cpu").eval()
voice_lock = Lock()


class Turn(BaseModel):
    session: UUID
    message: str = Field(min_length=1, max_length=600)


@app.post("/api/chat")
def chat(turn: Turn):
    key = str(turn.session)
    with closing(sqlite3.connect(DB)) as db, db:
        db.execute("CREATE TABLE IF NOT EXISTS sessions (id TEXT PRIMARY KEY, state TEXT)")
        db.execute("BEGIN IMMEDIATE")
        row = db.execute("SELECT state FROM sessions WHERE id=?", (key,)).fetchone()
        state = json.loads(row[0]) if row else new_state()
        result = respond(state, turn.message)
        db.execute("INSERT OR REPLACE INTO sessions VALUES (?,?)", (key, json.dumps(state)))
    return result


class Drawing(BaseModel):
    pixels: list[int] = Field(min_length=144*144, max_length=144*144)


def normalize(pixels):
    # Scale longest side to 20 pixels, then center by intensity as in MNIST.
    image = Image.fromarray(np.array(pixels, dtype=np.uint8).reshape(144, 144))
    box = image.getbbox()
    if not box or max(box[2]-box[0], box[3]-box[1]) < 16:
        raise HTTPException(422, "Draw a larger digit.")
    crop = image.crop(box)
    scale = 20 / max(crop.size)
    size = tuple(max(1, round(n*scale)) for n in crop.size)
    ink = np.array(crop.resize(size, Image.Resampling.LANCZOS), dtype=np.float32)/255
    if ink.sum() < 1:
        raise HTTPException(422, "Draw a clearer digit.")
    y, x = (np.indices(ink.shape)*ink).sum(axis=(1, 2))/ink.sum()
    left = min(28-size[0], max(0, round(13.5-x)))
    top = min(28-size[1], max(0, round(13.5-y)))
    canvas = torch.zeros(1, 1, 28, 28)
    canvas[0, 0, top:top+size[1], left:left+size[0]] = torch.from_numpy(ink)
    return canvas


@app.post("/api/digit")
def recognize(drawing: Drawing):
    if min(drawing.pixels) < 0 or max(drawing.pixels) > 255:
        raise HTTPException(422, "Invalid pixel range.")
    with torch.inference_mode():
        scores = cnn(normalize(drawing.pixels)).softmax(1)[0]
    return {"digit": scores.argmax().item(), "score": scores.max().item()}


@lru_cache(maxsize=1)
def recognizer():
    from faster_whisper import WhisperModel
    return WhisperModel(str(SPEECH), device="cpu", compute_type="int8", cpu_threads=2)


@app.post("/api/transcribe")
def transcribe(audio: UploadFile):
    if not (SPEECH / "model.bin").exists():
        raise HTTPException(503, "Run python setup_voice.py to enable Whisper, or type a message.")
    raw = audio.file.read(2_000_001)
    if len(raw) > 2_000_000:
        raise HTTPException(413, "Recording too large. Try a shorter phrase.")
    from faster_whisper.audio import decode_audio
    try:
        samples = decode_audio(io.BytesIO(raw), sampling_rate=16000)
    except Exception as exc:
        raise HTTPException(422, "Couldn’t decode audio. Try another recording.") from exc
    if not 1600 <= len(samples) <= 16000*20:
        raise HTTPException(422, "Record between 0.1 and 20 seconds.")
    with voice_lock:
        model = recognizer()
        start = perf_counter()
        segments, info = model.transcribe(
            samples, language="en", beam_size=3, vad_filter=True,
            vad_parameters={"min_silence_duration_ms": 450, "speech_pad_ms": 180}
        )
        transcript = " ".join(s.text.strip() for s in segments).strip()
        elapsed = round((perf_counter()-start)*1000)
    if not transcript:
        raise HTTPException(422, "No speech detected. Please try again.")
    return {"text": transcript, "duration": round(info.duration, 2),
            "kept": round(info.duration_after_vad, 2), "ms": elapsed}


app.mount("/", StaticFiles(directory=ROOT / "static", html=True), name="app")
