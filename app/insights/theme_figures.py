"""Recolor neutral plot pixels so saved evaluation figures match the active UI."""
from io import BytesIO
from PIL import Image
import numpy as np

LIGHT = {"paper": (244, 243, 237), "ink": (24, 38, 41), "line": (217, 222, 216)}
DARK = {"paper": (16, 25, 24), "ink": (231, 238, 234), "line": (52, 69, 64)}


def themed_figure_bytes(raw: bytes, dark: bool) -> bytes:
    """Preserve plotted colors while replacing white canvas and neutral axes."""
    palette = DARK if dark else LIGHT
    image = Image.open(BytesIO(raw)).convert("RGB")
    pixels = np.asarray(image).copy()
    spread = pixels.max(axis=2).astype("int16") - pixels.min(axis=2).astype("int16")
    brightness = pixels.mean(axis=2)
    pixels[(pixels >= 246).all(axis=2)] = palette["paper"]
    pixels[(spread <= 12) & (brightness <= 48)] = palette["ink"]
    pixels[(spread <= 16) & (brightness >= 170) & (brightness <= 238)] = palette["line"]
    image = Image.fromarray(pixels)
    output = BytesIO()
    image.save(output, format="PNG", optimize=True)
    return output.getvalue()
