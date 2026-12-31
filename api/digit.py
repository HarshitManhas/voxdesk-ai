"""Evaluate the same CNN as train.py without packaging PyTorch in the function."""
from pathlib import Path
import numpy as np
from fastapi import FastAPI, HTTPException
from drawing import Drawing, normalize

app = FastAPI()
with np.load(Path(__file__).resolve().parents[1] / "models/digits.npz") as params:
    weights = dict(params)


def predict(x):
    for layer in ("0", "3"):
        padded = np.pad(x, ((0, 0), (0, 0), (1, 1), (1, 1)))
        patches = np.lib.stride_tricks.sliding_window_view(padded, (3, 3), axis=(2, 3))
        x = np.einsum("bchwij,ocij->bohw", patches, weights[layer+".weight"], optimize=True)
        x += weights[layer+".bias"][None, :, None, None]
        b, c, h, w = x.shape
        x = np.maximum(x.reshape(b,c,h//2,2,w//2,2).max(axis=(3,5)), 0)
    x = x.reshape(len(x), -1)
    x = np.maximum(x @ weights["7.weight"].T + weights["7.bias"], 0)
    return x @ weights["10.weight"].T + weights["10.bias"]


@app.post("/{path:path}")
def recognize(drawing: Drawing):
    if min(drawing.pixels) < 0 or max(drawing.pixels) > 255:
        raise HTTPException(422, "Invalid pixel range.")
    logits = predict(normalize(drawing.pixels))[0]
    scores = np.exp(logits - logits.max())
    return {"digit": int(scores.argmax()), "score": float(scores.max()/scores.sum())}
