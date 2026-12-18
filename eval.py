"""Evaluasi pipeline end-to-end (smoke test pilot raw_images, kalibrasi validation, uji akhir test).

Contoh pemakaian:
    python eval.py --split pilot --limit 5
    python eval.py --split pilot --models gdino owlv2 --use-opus-mt
"""
import argparse
import csv
import json
import statistics
import time
from pathlib import Path
from PIL import Image

from src.detectors import detect_grounding_dino, detect_owlv2, detect_yolov8_coco
from src.geometry import arah_jam, coco_ke_xyxy, estimasi_jarak, format_arah_jam
from src.metrics import evaluasi_rekaman, hitung_kecerahan
from src.spatial import filter_head_noun, pilih_top1, resolve_spatial
from src.translator import gold_head, parse_kueri_kamus, terjemahkan_opus_mt

# 5 sampel lintas benda untuk smoke test pilot (raw_images) sesuai SOP Fase 4
PILOT_SAMPLE_FILES = [
    ("gambar_dompet_000.jpg", "dompet"),
    ("gambar_kacamata_000.jpg", "kacamata"),
    ("gambar_mouse_000.jpg", "mouse"),
    ("gambar_mouse2_000.jpg", "mouse"),
    ("gambar_pulpen_biru_000.jpg", "pulpen biru"),
]


def run_single_query(image, teks_id, model_name, th_gdino=0.25, text_th_gdino=0.25, th_owlv2=0.10,
                     use_resolver=False, translator_mode="kamus", *, strict=False, legacy_heads=False):
    """Jalankan kueri ID atau, dalam mode gold, teks Inggris acuan langsung.

    Sejak tahap 16A Grounding DINO memeriksa kata benda target dan acuan dari kamus,
    termasuk padanan watch/wristwatch. Dengan resolver, strict menolak relasi tanpa acuan.
    legacy_heads hanya untuk mereproduksi kontrol historis sebelum tahap 16A.
    """
    t0 = time.perf_counter()
    if translator_mode == "gold":
        if use_resolver or model_name not in ("gdino", "owlv2"):
            raise ValueError("Diagnosis gold memakai kueri utuh pada GDINO atau OWLv2")
        query_en = teks_id.strip()
        parsed = {"head_noun": gold_head(query_en)}
    else:
        parsed = parse_kueri_kamus(teks_id, include_ref_head=True)
        query_en = terjemahkan_opus_mt(teks_id) if translator_mode == "opus_mt" else parsed["full_en"]

    t_model0 = time.perf_counter()
    relational = use_resolver and parsed["relasi"] and parsed["ref_en"]
    if relational and model_name in ("gdino", "owlv2"):
        if model_name == "gdino":
            t_dets = detect_grounding_dino(image, parsed["target_en"], th_gdino, text_th_gdino)
            t_dets = filter_head_noun(t_dets, parsed["head_noun"], watch_alias=not legacy_heads)
            r_dets = detect_grounding_dino(image, parsed["ref_en"], th_gdino, text_th_gdino)
            if not legacy_heads:
                r_dets = filter_head_noun(r_dets, parsed["ref_head_noun"], watch_alias=True)
        else:
            dets = detect_owlv2(image, [parsed["target_en"], parsed["ref_en"]], th_owlv2)
            t_dets = [d for d in dets if d["label"] == parsed["target_en"]]
            r_dets = [d for d in dets if d["label"] == parsed["ref_en"]]
        top = resolve_spatial(t_dets, r_dets, parsed["relasi"], image.width, image.height, strict=strict)
    elif model_name == "gdino":
        dets = detect_grounding_dino(image, query_en, th_gdino, text_th_gdino)
        if translator_mode in ("kamus", "gold"):
            dets = filter_head_noun(dets, parsed["head_noun"], watch_alias=not legacy_heads)
        top = pilih_top1(dets)
    elif model_name == "owlv2":
        dets = detect_owlv2(image, [query_en], th_owlv2)
        top = pilih_top1(dets)
    elif model_name == "yolov8":
        top = pilih_top1(detect_yolov8_coco(image, parsed["target_en"], threshold=0.25))
    else:
        raise ValueError(f"Model tidak dikenal: {model_name}")

    t_model = time.perf_counter() - t_model0
    t_total = time.perf_counter() - t0

    if top is None:
        return {
            "query_en": query_en,
            "pred": None,
            "arah_jam": None,
            "arah_teks": "Objek tidak ditemukan",
            "jarak": None,
            "latency_model": t_model,
            "latency_total": t_total,
        }

    jam = arah_jam(top["box"], image.width, image.height)
    return {
        "query_en": query_en,
        "pred": top,
        "arah_jam": jam,
        "arah_teks": format_arah_jam(jam),
        "jarak": estimasi_jarak(top["box"], image.width, image.height),
        "latency_model": t_model,
        "latency_total": t_total,
    }


def run_pilot(root: Path, models, limit=5, translator_mode="kamus"):
    raw_dir = root / "raw_images"
    samples = [(raw_dir / fname, q) for fname, q in PILOT_SAMPLE_FILES[:limit] if (raw_dir / fname).exists()]
    if not samples:
        raise FileNotFoundError(f"Tidak ditemukan sampel pilot di {raw_dir}")

    print(f"=== SMOKE TEST PILOT ({len(samples)} gambar raw_images, translator={translator_mode}) ===")
    for model_name in models:
        latencies = []
        print(f"\n[Model: {model_name}]")
        for img_path, q in samples:
            with Image.open(img_path) as im:
                im_rgb = im.convert("RGB")
                cerah = hitung_kecerahan(im_rgb)
                res = run_single_query(im_rgb, q, model_name, translator_mode=translator_mode)
            latencies.append(res["latency_total"])
            pred = res["pred"]
            if pred:
                box_s = [round(v, 1) for v in pred["box"]]
                print(
                    f"  {img_path.name} | '{q}' -> '{res['query_en']}' | score={pred['score']:.3f} "
                    f"| {res['arah_teks']} | ymax={res['jarak']['jarak_ymax']} area={res['jarak']['jarak_area']} "
                    f"| kecerahan={cerah:.1f} | {res['latency_total']:.2f}s | box={box_s}"
                )
            else:
                print(f"  {img_path.name} | '{q}' -> '{res['query_en']}' | ABSTENTION | kecerahan={cerah:.1f} | {res['latency_total']:.2f}s")
        print(f"  Median latency ({model_name}, n={len(latencies)}): {statistics.median(latencies):.2f}s")


def _load_split_records(root: Path, split: str):
    coco_name = "annotations_val.json" if split == "validation" else "annotations_test.json"
    coco_path = root / split / coco_name
    queries_path = root / "queries.csv"
    if not queries_path.exists():
        raise FileNotFoundError(f"{queries_path} belum dibuat. Lengkapi dataset & queries.csv terlebih dahulu.")
    if not coco_path.exists():
        raise FileNotFoundError(f"{coco_path} tidak ditemukan.")

    coco = json.loads(coco_path.read_text(encoding="utf-8"))
    img_map = {im["file_name"]: im for im in coco["images"]}
    ann_map = {a["id"]: a for a in coco["annotations"]}

    with open(queries_path, newline="", encoding="utf-8-sig") as f:
        rows = [r for r in csv.DictReader(f) if r["split"].strip() == split]
    return img_map, ann_map, rows


def run_split_eval(root: Path, split: str, models, th_gdino=0.25, text_th_gdino=0.25, th_owlv2=0.10,
                   use_resolver=False, translator_mode="kamus", *, strict=False):
    if translator_mode == "gold" and split != "validation":
        raise ValueError("Diagnosis gold hanya untuk validasi")
    img_map, ann_map, rows = _load_split_records(root, split)
    print(f"=== EVALUASI SPLIT={split} ({len(rows)} kueri, translator={translator_mode}, resolver={use_resolver}, strict={strict}) ===")
    for model_name in models:
        records = []
        lat_model, lat_total = [], []
        for r in rows:
            fname = r["image"].strip()
            img_info = img_map[fname]
            img_path = root / split / "images" / fname
            gt_box = None if r["tipe"].strip() == "negatif" else coco_ke_xyxy(ann_map[int(r["annotation_id"])]["bbox"])
            with Image.open(img_path) as im:
                im_rgb = im.convert("RGB")
                out = run_single_query(
                    im_rgb, r["teks_en_gold" if translator_mode == "gold" else "teks_id"], model_name,
                    th_gdino=th_gdino, text_th_gdino=text_th_gdino, th_owlv2=th_owlv2,
                    use_resolver=use_resolver, translator_mode=translator_mode, strict=strict,
                )
            lat_model.append(out["latency_model"])
            lat_total.append(out["latency_total"])
            records.append({
                "tipe": r["tipe"].strip(),
                "pred_box": None if out["pred"] is None else out["pred"]["box"],
                "gt_box": gt_box,
                "W": img_info["width"],
                "H": img_info["height"],
            })

        summary = evaluasi_rekaman(records)
        acc, lo, hi = summary["acc1"]
        ch, ch_lo, ch_hi = summary["center_hit"]
        far, f_lo, f_hi = summary["far"]
        print(
            f"\n[{model_name}] pos={summary['n_pos']} neg={summary['n_neg']} | "
            f"Acc@1={acc:.3f} [{lo:.3f},{hi:.3f}] | Center-hit={ch:.3f} [{ch_lo:.3f},{ch_hi:.3f}] | "
            f"FAR={far:.3f} [{f_lo:.3f},{f_hi:.3f}] | "
            f"Median latency model={statistics.median(lat_model):.2f}s total={statistics.median(lat_total):.2f}s"
        )


def main():
    parser = argparse.ArgumentParser(description="Evaluasi pipeline Visual Grounding & Arah Jam")
    parser.add_argument("--root", type=Path, default=Path("dataset"))
    parser.add_argument("--split", choices=["pilot", "validation", "test"], default="pilot")
    parser.add_argument("--models", nargs="+", choices=["gdino", "owlv2", "yolov8"], default=["gdino", "owlv2"])
    parser.add_argument("--limit", type=int, default=5, help="Jumlah sampel untuk --split pilot")
    parser.add_argument("--th-gdino", type=float, default=0.25)
    parser.add_argument("--text-th-gdino", type=float, default=0.25)
    parser.add_argument("--th-owlv2", type=float, default=0.10)
    parser.add_argument("--resolver", action="store_true")
    parser.add_argument("--strict", action="store_true",
                        help="Dengan --resolver, tolak kueri relasi jika acuan tidak ditemukan")
    language = parser.add_mutually_exclusive_group()
    language.add_argument("--use-opus-mt", action="store_true")
    language.add_argument("--gold", action="store_true", help="Jalankan teks Inggris acuan utuh pada validasi")
    parser.add_argument("--allow-test", action="store_true", help="Konfirmasi eksplisit untuk menjalankan evaluasi akhir test 1x")
    args = parser.parse_args()
    if args.strict and (not args.resolver or args.split == "pilot" or "yolov8" in args.models):
        parser.error("--strict memerlukan --resolver pada split validation/test dengan gdino atau owlv2")

    if args.gold and (args.split != "validation" or args.resolver or "yolov8" in args.models):
        parser.error("--gold memerlukan --split validation tanpa resolver, dengan gdino atau owlv2")
    translator_mode = "gold" if args.gold else "opus_mt" if args.use_opus_mt else "kamus"
    if args.split == "pilot":
        run_pilot(args.root, args.models, limit=args.limit, translator_mode=translator_mode)
    else:
        if args.split == "test" and not args.allow_test:
            raise SystemExit("DITOLAK: Jangan menyentuh --split test sebelum kalibrasi validation dibekukan. Tambahkan --allow-test hanya untuk evaluasi akhir 1x.")
        run_split_eval(
            args.root, args.split, args.models,
            th_gdino=args.th_gdino, text_th_gdino=args.text_th_gdino, th_owlv2=args.th_owlv2,
            use_resolver=args.resolver, translator_mode=translator_mode, strict=args.strict,
        )


if __name__ == "__main__":
    main()
