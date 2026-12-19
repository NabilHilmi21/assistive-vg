"""Eksperimen validasi 18A–B. Prediksi yang ditolak tidak diganti kandidat lain."""
from src.geometry import hitung_iou
from src.pipeline import HUES, color_fraction


def dominant(rgb, text, pred):
    """Verifikasi warna kotak teratas di RGB asli. Ikatan mengikuti urutan HUES."""
    color = next((w for w in text.lower().split() if w in HUES), None)
    if not pred or not color:
        return pred, {}
    shares = {c: color_fraction(rgb, pred["box"], c) for c in HUES}
    return (pred if max(shares, key=shares.get) == color else None), shares


def cascade(detect, *, verify=True, min_iou=.5):
    """Pertahankan jawaban utama. Jawaban cadangan memerlukan persetujuan lokasi."""
    first = detect("owl_v1")
    if first:
        return first, "utama", None
    other = detect("owl_A")
    if not other:
        return None, "tanpa kandidat", None
    if not verify:
        return other, "tanpa verifikasi", None
    ref = detect("gdino_v1")
    if not ref:
        return None, "tanpa konfirmasi", None
    overlap = hitung_iou(other["box"], ref["box"])
    if overlap < min_iou:
        return None, "lokasi berbeda", overlap
    return other, "terkonfirmasi", overlap
