"""Ekstrak frame dari SATU video = SATU scene ke dataset/<split>/images/ dan catat ke dataset/metadata.csv.

Contoh:
    python scripts/video_extractor.py videos/kerja_terang_05.mp4 --split validation --kepadatan padat
(split dan kepadatan per scene: lihat Lembar Skenario di docs/PLANNING_PENGUMPULAN_DATASET.md §4)

Nama file video HARUS <lokasi>_<pencahayaan>_<nn>.mp4 (mis. kerja_terang_01). Nama itu jadi video_id,
dan split ditetapkan per video_id: satu scene tidak boleh muncul di validation sekaligus test (kebocoran data).
"""
import argparse
import csv
import math
import re
import sys
from pathlib import Path

import cv2
import numpy as np

ID_RE = re.compile(r"^(kerja|makan|nakas)_(terang|redup|kontras)_\d{2}$")
SPLITS = ("validation", "test")
KEPADATAN = ("renggang", "sedang", "padat")
KOLOM = ["image", "video_id", "split", "lokasi", "pencahayaan", "kepadatan", "kecerahan", "catatan"]
ROTASI_CV = {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}


def _gagal(pesan):
    raise SystemExit(f"ERROR: {pesan}")


def _sudah_ada(root, video_id):
    meta = root / "metadata.csv"
    if meta.exists():
        with open(meta, newline="", encoding="utf-8-sig") as f:
            if any(r.get("video_id") == video_id for r in csv.DictReader(f)):
                return True
    return any(any((root / s / "images").glob(f"{video_id}_*.jpg")) for s in SPLITS)


def _kecilkan(frame, max_side):
    h, w = frame.shape[:2]
    if max(h, w) <= max_side:
        return frame
    k = max_side / max(h, w)
    return cv2.resize(frame, (max(1, round(w * k)), max(1, round(h * k))), interpolation=cv2.INTER_AREA)


def _putar(frame, rotasi):
    kode = ROTASI_CV.get(rotasi % 360)
    return cv2.rotate(frame, kode) if kode is not None else frame


def _baca_kandidat(video, interval, trim, max_side):
    """Ambil frame tiap `interval` detik, buang `trim` detik di awal/akhir (getaran saat tekan rekam)."""
    cap = cv2.VideoCapture(str(video), cv2.CAP_FFMPEG)
    if not cap.isOpened():
        _gagal(f"tidak bisa membuka video: {video}")
    cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)  # putar sesuai metadata rotasi HP
    auto = cap.get(cv2.CAP_PROP_ORIENTATION_AUTO) == 1
    rotasi = int(cap.get(cv2.CAP_PROP_ORIENTATION_META) or 0)
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or not math.isfinite(fps) or fps <= 0:
        print("PERINGATAN: FPS tidak terbaca, dianggap 30.")
        fps = 30.0
    step, awal, ekor = max(1, round(fps * interval)), round(fps * trim), round(fps * trim)

    kandidat, i, bentuk = [], 0, None
    while cap.grab():
        if i >= awal and (i - awal) % step == 0:
            ok, f = cap.retrieve()
            if ok:
                if not auto:
                    f = _putar(f, rotasi)
                bentuk = f.shape[:2]
                kandidat.append((i, _kecilkan(f, max_side)))
        i += 1
    cap.release()
    if not kandidat:
        _gagal(f"video terlalu pendek/kosong untuk interval={interval}s trim={trim}s: {video}")

    h, w = bentuk
    if h >= w:
        _gagal(f"{video} berorientasi PORTRAIT/persegi ({w}x{h}). Rekam ulang landscape (aturan dataset).")
    frames = [f for idx, f in kandidat if idx < i - ekor]
    if not frames:
        _gagal(f"video terlalu pendek (< 2x trim={trim}s): {video}")
    return frames


def _saring(frames, dup, max_frames):
    gray = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in frames]
    skor = [cv2.Laplacian(g, cv2.CV_64F).var() for g in gray]
    batas = 0.5 * float(np.median(skor))  # relatif: ambang absolut tergantung pencahayaan
    simpan, thumbs = [], []
    for f, g, s in zip(frames, gray, skor):
        if s < batas:
            continue  # blur dibanding frame lain di video yang sama
        t = cv2.resize(g, (32, 18), interpolation=cv2.INTER_AREA).astype(np.float32)
        if any(np.abs(t - o).mean() < dup for o in thumbs):
            continue
        simpan.append(f)
        thumbs.append(t)
    if len(simpan) > max_frames:
        pilih = np.unique(np.linspace(0, len(simpan) - 1, max_frames).round().astype(int))
        simpan = [simpan[i] for i in pilih]
    return simpan


def _tulis_metadata(meta, baris):
    baru = not meta.exists() or meta.stat().st_size == 0
    if not baru:
        with open(meta, newline="", encoding="utf-8-sig") as f:
            header = next(csv.reader(f), None)
        if header != KOLOM:
            _gagal(f"header metadata.csv tidak sesuai {KOLOM}: {header}")
        if not meta.read_bytes().endswith((b"\n", b"\r")):
            with open(meta, "a", encoding="utf-8") as f:
                f.write("\n")
    with open(meta, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if baru:
            w.writerow(KOLOM)
        w.writerows(baris)


def ekstrak(video, split, kepadatan, root="dataset", interval=2.0, trim=1.0, max_frames=5,
            max_side=1280, dup=6.0, catatan=""):
    video, root = Path(video), Path(root)
    video_id = video.stem
    m = ID_RE.match(video_id)
    if not m:
        _gagal(f"nama video '{video_id}' harus <kerja|makan|nakas>_<terang|redup|kontras>_<nn>, mis. kerja_terang_01")
    if split not in SPLITS:
        _gagal(f"split harus salah satu dari {SPLITS}")
    if kepadatan not in KEPADATAN:
        _gagal(f"kepadatan harus salah satu dari {KEPADATAN}")
    if (max_frames < 1 or max_side < 1 or not (math.isfinite(interval) and interval > 0)
            or not (math.isfinite(trim) and trim >= 0) or not (math.isfinite(dup) and dup >= 0)):
        _gagal("max_frames>=1, max_side>=1, interval>0, trim>=0, dup>=0 (harus finite)")
    if not video.exists():
        _gagal(f"video tidak ditemukan: {video}")
    if _sudah_ada(root, video_id):
        _gagal(f"video_id '{video_id}' sudah ada (di split mana pun). Tidak menimpa; satu scene hanya boleh di satu split.")

    frames = _saring(_baca_kandidat(video, interval, trim, max_side), dup, max_frames)
    out = root / split / "images"
    out.mkdir(parents=True, exist_ok=True)
    simpan, baris = [], []
    try:  # tulis foto dan metadata bersama-sama; rollback foto jika salah satu gagal
        for n, fr in enumerate(frames, 1):
            path = out / f"{video_id}_{n:02d}.jpg"
            ok, buf = cv2.imencode(".jpg", fr, [cv2.IMWRITE_JPEG_QUALITY, 95])  # imwrite gagal di path non-ASCII (Windows)
            if not ok:
                _gagal(f"gagal meng-encode {path}")
            path.write_bytes(buf.tobytes())
            simpan.append(path)
            kecerahan = round(float(cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY).mean()), 1)
            baris.append([path.name, video_id, split, m.group(1), m.group(2), kepadatan, kecerahan, catatan])
        _tulis_metadata(root / "metadata.csv", baris)
    except BaseException:
        for p in simpan:
            p.unlink(missing_ok=True)
        raise
    print(f"{video_id}: {len(simpan)} foto -> {out}")
    if len(simpan) < 4:
        print(f"PERINGATAN: hanya {len(simpan)} foto (target 5). Rekam ulang lebih lama/lebih pelan.")
    return simpan


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video")
    ap.add_argument("--split", required=True, choices=SPLITS)
    ap.add_argument("--kepadatan", required=True, choices=KEPADATAN)
    ap.add_argument("--root", default="dataset")
    ap.add_argument("--interval", type=float, default=2.0, help="detik antar kandidat frame")
    ap.add_argument("--trim", type=float, default=1.0, help="detik dibuang di awal & akhir video")
    ap.add_argument("--max-frames", type=int, default=5)
    ap.add_argument("--max-side", type=int, default=1280)
    ap.add_argument("--dup", type=float, default=6.0, help="ambang beda frame (turunkan ke ~3 untuk video redup)")
    ap.add_argument("--catatan", default="")
    a = ap.parse_args()
    ekstrak(a.video, a.split, a.kepadatan, a.root, a.interval, a.trim, a.max_frames, a.max_side,
            dup=a.dup, catatan=a.catatan)
    sys.exit(0)
