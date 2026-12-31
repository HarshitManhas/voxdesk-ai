"""CPU-only Whisper with embedded Silero VAD for the Vercel runtime."""
from functools import lru_cache
from pathlib import Path
from threading import Lock
from time import perf_counter
import io
import wave
import numpy as np
from fastapi import FastAPI, HTTPException, UploadFile

app = FastAPI()
models = Path(__file__).resolve().parents[1] / "models"
lock = Lock()


@lru_cache(maxsize=1)
def load_model():
    from pywhispercpp.model import Model
    return Model(str(models/"tiny.bin"), language="en", n_threads=2,
                 no_context=True, vad=True, vad_model_path=str(models/"silero.bin"),
                 print_progress=False, print_realtime=False)


@app.post("/{path:path}")
def transcribe(audio: UploadFile):
    raw = audio.file.read(650001)
    if len(raw) > 650000:
        raise HTTPException(413, "Use a shorter recording.")
    try:
        with wave.open(io.BytesIO(raw), "rb") as wav:
            if (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) != (16000, 1, 2):
                raise ValueError
            data = np.frombuffer(wav.readframes(320001), dtype="<i2").astype(np.float32)/32768
    except (wave.Error, EOFError, ValueError) as exc:
        raise HTTPException(422, "Invalid recording.") from exc
    if not 1600 <= len(data) <= 320000:
        raise HTTPException(422, "Record between 0.1 and 20 seconds.")
    if not lock.acquire(blocking=False):
        raise HTTPException(429, "Voice processing is busy. Please retry.")
    try:
        model = load_model()
        start = perf_counter()
        segments = model.transcribe(data)
        text = " ".join(segment.text.strip() for segment in segments).strip()
        ms = round((perf_counter()-start)*1000)
    finally:
        lock.release()
    if not text:
        raise HTTPException(422, "No speech detected. Please try again.")
    return {"text": text, "duration": round(len(data)/16000, 2), "ms": ms}
