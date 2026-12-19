"""Pencarian satu foto dengan konfigurasi uji akhir, tanpa memuat bank kueri."""
from io import BytesIO
import json
from pathlib import Path
import subprocess
import sys

from PIL import Image, ImageDraw, ImageOps

import freeze
from eval import run_single_query

LOCK_V1 = "844fca2fa66cd7b2c7b1bebcfd05432a87941fb7e30b1e649ea4f26e4560bde6"


def configuration(model):
    """Periksa hanya kode dan bobot inferensi. Data uji tidak diperlukan."""
    if freeze.digest(freeze.LOCK) != LOCK_V1:
        raise ValueError("Konfigurasi berbeda dari versi uji akhir.")
    cfg = json.loads(freeze.LOCK.read_bytes())
    if freeze.environment() != cfg["lingkungan"]:
        raise ValueError("Lingkungan CPU berbeda dari versi uji akhir.")
    for name, digest in cfg["sha256_teks_lf_foto_biner"].items():
        if name.endswith(".py") and freeze.digest(Path(name)) != digest:
            raise ValueError(f"Kode berubah pada {name}")
    weights = cfg["model"][model]
    folder = freeze.snapshot(weights)
    files = {p.relative_to(folder).as_posix(): freeze.digest(p, binary=True)
             for p in folder.rglob("*") if p.is_file()}
    if files != weights["sha256_snapshot"]:
        raise ValueError("Berkas model lokal tidak cocok dengan versi uji akhir.")
    return cfg


def decode(data):
    try:
        with Image.open(BytesIO(data), formats=("JPEG", "PNG", "WEBP")) as image:
            # OWLv2 melengkapi foto menjadi persegi sebelum mengubah ukuran.
            if max(image.size) > 6000:
                raise ValueError("Sisi foto terlalu panjang. Gunakan maksimal 6000 piksel per sisi.")
            if image.width * image.height > 24_000_000:
                raise ValueError("Resolusi foto melebihi 24 megapiksel. Kecilkan foto lalu coba lagi.")
            return ImageOps.exif_transpose(image).convert("RGB")
    except (OSError, SyntaxError, Image.DecompressionBombError) as exc:
        raise ValueError("Foto tidak terbaca. Gunakan JPG, PNG, atau WebP yang valid.") from exc


def normalize(query):
    return " ".join(query.replace("_", " ").split())


def search(image, query, model, cfg):
    pipeline, models = cfg["pipeline"], cfg["model"]
    selected = models[model]
    return run_single_query(
        image, query, model, th_owlv2=models["owlv2"]["ambang"], th_gdino=models["gdino"]["ambang"],
        text_th_gdino=pipeline["text_th_gdino"], use_resolver=pipeline["use_resolver"],
        translator_mode=pipeline["translator_mode"], legacy_heads=pipeline["legacy_heads"],
        strict=selected["kebijakan"] == "ketat", variant=selected["varian"],
        snapshot_path=freeze.snapshot(selected),
    )


def mark(image, box):
    marked = image.copy()
    draw = ImageDraw.Draw(marked)
    width = max(2, round(min(image.size) / 150))
    draw.rectangle(box, outline="#102a2d", width=width + 2)
    draw.rectangle(box, outline="#ffdb43", width=width)
    return marked


def guidance(result):
    if result["pred"] is None:
        return "Benda tidak ditemukan."
    message = f"Benda terdeteksi {result['arah_teks']}. Perkiraan jarak {result['jarak']['jarak_area']}."
    if len(result.get("prompts", [])) > 1:
        message += " Posisi terhadap benda acuan belum pasti."
    return message


def speech(text):
    # gTTS 2.2.4 tidak memiliki timeout. Batasi seluruh proses sintesis.
    try:
        audio = subprocess.run(
            [sys.executable, "-B", str(Path(__file__).with_name("suara.py")), text],
            capture_output=True, check=True, timeout=8,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    if audio.startswith(b"ID3") or (len(audio) > 1 and audio[0] == 255 and audio[1] >= 224):
        return audio
    return None
