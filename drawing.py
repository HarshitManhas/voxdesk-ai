from fastapi import HTTPException
import numpy as np
from PIL import Image
from pydantic import BaseModel, Field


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
    canvas = np.zeros((1, 1, 28, 28), dtype=np.float32)
    canvas[0, 0, top:top+size[1], left:left+size[0]] = ink
    return canvas


