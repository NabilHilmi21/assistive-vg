"""Pascaproses varian A–D dengan verifikasi warna pada RGB asli."""
import math

import cv2
import numpy as np
from PIL import Image

from src.spatial import pilih_top1, resolve_spatial
from src.translator import parse_kueri_kamus

HUES = {"merah": ((0, 9), (170, 179)), "oranye": ((10, 24),), "biru": ((90, 135),)}


def enhance(rgb):
    lab = cv2.cvtColor(np.asarray(rgb), cv2.COLOR_RGB2Lab)
    lab[:, :, 0] = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(lab[:, :, 0])
    return Image.fromarray(cv2.cvtColor(lab, cv2.COLOR_Lab2RGB))


def template(phrase):
    plural = phrase.split()[-1] in {"keys", "scissors", "glasses", "eyeglasses", "sunglasses", "notes"}
    article = "" if plural else ("an " if phrase[0] in "aeiou" else "a ")
    return "a photo of " + article + phrase


def color_fraction(rgb, box, color):
    x, y, u, v = box
    x, y = max(0, math.floor(x)), max(0, math.floor(y))
    u, v = min(rgb.width, math.ceil(u)), min(rgb.height, math.ceil(v))
    if u <= x or v <= y:
        return 0.0
    hsv = cv2.cvtColor(np.asarray(rgb)[y:v, x:u], cv2.COLOR_RGB2HSV)
    h = hsv[:, :, 0]
    match = np.zeros_like(h, dtype=bool)
    for low, high in HUES[color]:
        match |= (h >= low) & (h <= high)
    return float((match & (hsv[:, :, 1] >= 80) & (hsv[:, :, 2] >= 45)).mean())


def select_candidate(rgb, teks_id, targets, references, threshold, strict=False, *, parsed=None):
    """Kandidat sudah disaring menurut label. Terapkan ambang sebelum resolver dan warna."""
    parsed = parsed or parse_kueri_kamus(teks_id)
    passed = [d for d in targets if d["score"] > threshold]
    if parsed["relasi"]:
        refs = [d for d in references if d["score"] > threshold]
        return resolve_spatial(passed, refs, parsed["relasi"], *rgb.size, strict=strict)

    words = teks_id.lower().replace("_", " ").split()
    black = words == ["pulpen", "hitam"]
    color = next((w for w in words if w in HUES), None)
    if not color and not black:
        return pilih_top1(passed)

    # Pulpen hitam mendapat penalti bila kotaknya mengandung banyak piksel biru.
    ranked = []
    for det in passed:
        share = color_fraction(rgb, det["box"], color or "biru")
        if black or share >= .02:
            bonus = (-.2 if black else .2) * min(share / .1, 1)
            ranked.append((det["score"] + bonus, det))
    return max(ranked, key=lambda pair: pair[0])[1] if ranked else None
