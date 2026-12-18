"""Baca kandidat validasi dari hasil eksperimen yang tersimpan di repositori."""
import csv
import hashlib
import json
from pathlib import Path

from src.geometry import coco_ke_xyxy
from src.pipeline import template
from src.spatial import filter_head_noun, pilih_top1
from src.translator import parse_kueri_kamus

ROOT = Path("dataset")
RESULTS = Path("results")
PRIOR = RESULTS / "validasi_diagnostik"
START = {"owlv2": 100, "gdino": 250}


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def annotations():
    coco = json.loads((ROOT / "validation/annotations_val.json").read_text(encoding="utf-8-sig"))
    names = {im["id"]: im["file_name"] for im in coco["images"]}
    categories = {c["id"]: c["name"] for c in coco["categories"]}
    boxes = {name: {} for name in names.values()}
    for ann in coco["annotations"]:
        per_image = boxes[names[ann["image_id"]]]
        per_image[ann["id"]] = categories[ann["category_id"]], coco_ke_xyxy(ann["bbox"])
    return boxes


def _records(folder, model, suffix=""):
    path = RESULTS / folder / f"{model}{suffix}.jsonl"
    for line in path.read_text(encoding="utf8").splitlines():
        rec = json.loads(line)
        if rec["split"] != "validation" or rec["model"] != model:
            raise ValueError(f"Model atau split tidak cocok di {path}")
        yield rec


def _baseline(model):
    rows = list(_records("validasi_lengkap", model))
    queries = [q for q in read_csv(ROOT / "queries.csv") if q["split"] == "validation"]
    meta = {r["image"]: r for r in read_csv(ROOT / "metadata.csv") if r["split"] == "validation"}
    cfg = json.loads((PRIOR / f"{model}_config.json").read_text())
    if len(queries) != 60 or len({q["query_id"] for q in queries}) != 60 or len(meta) != 20:
        raise ValueError("Ukuran bank validasi berubah")
    boxes = annotations()
    for name in meta:
        digest = hashlib.sha256((ROOT / "validation/images" / name).read_bytes()).hexdigest()
        if digest != cfg["foto_sha256"][name]:
            raise ValueError(f"Foto berubah: {name}")
    for r, q in zip(rows, queries, strict=True):
        name = q["image"]
        gt = None if q["tipe"] == "negatif" else list(boxes[name][int(q["annotation_id"])][1])
        if gt != r["gt_box"] or any(r[key] != value for key, value in q.items()):
            raise ValueError(f"Kueri atau anotasi berubah: {q['query_id']}")
        if any(meta[name][key] != r[key] for key in ("video_id", "pencahayaan", "kepadatan")):
            raise ValueError(f"Metadata berubah: {name}")
    return rows


def load_candidates(model):
    """Gabungkan top-1 biasa, seluruh kandidat warna/relasi dan inferensi ulang jam tangan."""
    rows = _baseline(model)
    floor = START[model] / 1000
    spatial = {d["query_id"]: d for d in _records("validasi_spasial", model)}
    saved = {(d["tahap"], d["query_id"]): d for d in _records("validasi_prompt_clahe", model)}
    colors = {d["query_id"]: d for d in _records("validasi_akhir", model, "_warna")}
    watch = {(d["variant"], d["query_id"]): d for d in _records(PRIOR.name, model)
             if d["variant"] != "gold"}
    if (len(spatial), len(saved), len(colors), len(watch)) != (12, 180, 25, 4 if model == "gdino" else 0):
        raise ValueError("Kandidat tidak lengkap")
    variants = {s: [] for s in "ABCD"}
    for r in rows:
        key = r["query_id"]
        p = parse_kueri_kamus(r["teks_id"], include_ref_head=True)
        phrases = [word for word in (p["target_en"], p["ref_en"]) if word]
        if p["full_en"] != r["query_en"] or bool(p["relasi"]) != (key in spatial):
            raise ValueError(f"Kamus berubah: {key}")
        for s, items in variants.items():
            prompts = list(map(template, phrases)) if s in "BD" else phrases
            if s != "A" or key in colors:
                record = colors[key] if s == "A" else saved[s, key]
                if (record["image"], record["prompts"], record["floor"], record["clahe"]) != (
                        r["image"], prompts, floor, s in "CD"):
                    raise ValueError(f"Parameter berubah: {key}")
                targets, refs = record["targets"], record["references"]
            elif key in spatial:
                record = spatial[key]
                if record["threshold"] != floor or record["parsed"] != parse_kueri_kamus(r["teks_id"]):
                    raise ValueError(f"Relasi berubah: {key}")
                targets, refs = record["targets"], record["references"]
            else:
                targets, refs = [r["pred"]] if r["pred"] else [], []
            if s == "A" and not p["relasi"] and pilih_top1(targets) != r["pred"]:
                raise ValueError(f"Top-1 berbeda: {key}")
            if model == "gdino":
                if p["head_noun"] == "watch":
                    raw = watch[s, key]
                    if (raw["image"], raw["prompt"], raw["clahe"]) != (r["image"], prompts[0], s in "CD"):
                        raise ValueError(f"Kandidat jam tangan tidak sesuai: {key}")
                    targets = raw["raw"]
                targets = filter_head_noun(targets, p["head_noun"], watch_alias=True)
                refs = filter_head_noun(refs, p["ref_head_noun"], watch_alias=True)
            elif any(d["label"] != prompts[i] for i, group in enumerate((targets, refs)) for d in group):
                raise ValueError(f"Label OWLv2 tidak sesuai: {key}")
            if any(not floor < d["score"] <= 1 for d in targets + refs):
                raise ValueError(f"Skor kandidat tidak sesuai: {key}")
            items.append(dict(split="validation", teks_id=r["teks_id"], prompts=prompts,
                              relation=p["relasi"], targets=targets, references=refs, floor=floor))
    return rows, variants
