"""Evaluasi pipeline end-to-end (smoke test pilot raw_images, kalibrasi validation, uji akhir test).

Contoh pemakaian:
    python eval.py --split pilot --limit 5
    python eval.py --split pilot --models gdino owlv2 --use-opus-mt
    python eval.py --split validation --models owlv2 --variant A --th-owlv2 0.237 --output run.json
"""
import argparse
import csv
import hashlib
import json
import statistics
import time
from pathlib import Path
from PIL import Image

from src.detectors import detect_grounding_dino, detect_owlv2, detect_yolov8_coco
from src.geometry import arah_jam, coco_ke_xyxy, estimasi_jarak, format_arah_jam
from src.metrics import evaluasi_rekaman, hitung_kecerahan
from src.pipeline import enhance, select_candidate, template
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
                     use_resolver=False, translator_mode="kamus", *, strict=False, legacy_heads=False,
                     variant=None, snapshot_path=None):
    """Jalankan kueri ID atau, dalam mode gold, teks Inggris acuan langsung.

    Sejak tahap 16A Grounding DINO memeriksa kata benda target dan acuan dari kamus,
    termasuk padanan watch/wristwatch. Dengan resolver, strict menolak relasi tanpa acuan.
    legacy_heads hanya untuk mereproduksi kontrol historis sebelum tahap 16A.
    """
    t0 = time.perf_counter()
    if variant is not None:
        if (variant not in ("A", "B", "C", "D") or translator_mode != "kamus"
                or model_name not in ("gdino", "owlv2") or legacy_heads):
            raise ValueError("Varian A-D memerlukan kamus dan OWLv2 atau Grounding DINO")
        use_resolver = True
    if translator_mode == "gold":
        if use_resolver or model_name not in ("gdino", "owlv2"):
            raise ValueError("Diagnosis gold memakai kueri utuh pada GDINO atau OWLv2")
        query_en = teks_id.strip()
        parsed = {"head_noun": gold_head(query_en)}
    else:
        parsed = parse_kueri_kamus(teks_id, include_ref_head=True)
        query_en = terjemahkan_opus_mt(teks_id) if translator_mode == "opus_mt" else parsed["full_en"]

    relational = use_resolver and parsed["relasi"] and parsed["ref_en"]
    prompts = [parsed["target_en"], parsed["ref_en"]] if relational else [query_en]
    if variant in ("B", "D"):
        prompts = [template(phrase) for phrase in prompts]
    detector_image = enhance(image) if variant in ("C", "D") else image
    refs = []
    source = {"model_id": str(snapshot_path)} if snapshot_path else {}
    t_model0 = time.perf_counter()
    if model_name == "gdino":
        threshold = th_gdino
        targets = detect_grounding_dino(detector_image, prompts[0], threshold, text_th_gdino, **source)
        if relational:
            refs = detect_grounding_dino(detector_image, prompts[1], threshold, text_th_gdino, **source)
    elif model_name == "owlv2":
        threshold = th_owlv2
        dets = detect_owlv2(detector_image, prompts, threshold, **source)
    elif model_name == "yolov8":
        targets = detect_yolov8_coco(image, parsed["target_en"], threshold=0.25)
    else:
        raise ValueError(f"Model tidak dikenal: {model_name}")
    t_model = time.perf_counter() - t_model0

    if model_name == "gdino":
        if relational or translator_mode in ("kamus", "gold"):
            targets = filter_head_noun(targets, parsed["head_noun"], watch_alias=not legacy_heads)
        if relational and not legacy_heads:
            refs = filter_head_noun(refs, parsed["ref_head_noun"], watch_alias=True)
    elif model_name == "owlv2":
        targets = [d for d in dets if d["label"] == prompts[0]] if relational else dets
        if relational:
            refs = [d for d in dets if d["label"] == prompts[1]]

    if variant:
        top = select_candidate(image, teks_id, targets, refs, threshold, strict, parsed=parsed)
    elif relational and model_name != "yolov8":
        top = resolve_spatial(targets, refs, parsed["relasi"], image.width, image.height, strict=strict)
    else:
        top = pilih_top1(targets)

    jam = arah_jam(top["box"], image.width, image.height) if top else None
    result = {
        "query_en": query_en,
        "prompts": prompts,
        "pred": top,
        "arah_jam": jam,
        "arah_teks": format_arah_jam(jam) if top else "Objek tidak ditemukan",
        "jarak": estimasi_jarak(top["box"], image.width, image.height) if top else None,
        "latency_model": t_model,
    }
    result["latency_total"] = time.perf_counter() - t0
    return result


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


def checkpoint(path, key, predict):
    """Simpan prediksi per kueri agar interupsi tidak mengulang kueri yang selesai."""
    def checksum(data):
        return hashlib.sha256(json.dumps(data, sort_keys=True, allow_nan=False).encode()).hexdigest()

    if path.exists():
        saved = json.loads(path.read_text(encoding="utf-8"))
        if saved.pop("sha256") != checksum(saved) or saved["key"] != key:
            raise ValueError(f"Prediksi tersimpan tidak cocok {path}")
        return saved["result"]
    data = dict(key=key, result=predict())
    partial = path.with_suffix(".part")
    partial.write_text(json.dumps(dict(data, sha256=checksum(data))), encoding="utf-8")
    partial.replace(path)
    return data["result"]


def run_split_eval(root: Path, split: str, models, th_gdino=0.25, text_th_gdino=0.25, th_owlv2=0.10,
                   use_resolver=False, translator_mode="kamus", *, strict=False, variant=None, output=None,
                   allow_test=False):
    if split == "test":
        if not allow_test:
            raise ValueError("Evaluasi test memerlukan kunci dan konfirmasi eksplisit")
        import freeze
        from filelock import FileLock

        cfg = freeze.verify()
        lock_hash = freeze.digest(freeze.LOCK)
        output = Path("results/test_final/hasil.json")
        output.parent.mkdir(parents=True, exist_ok=True)
        variant, = {m["varian"] for m in cfg["model"].values()}
        policy, = {m["kebijakan"] for m in cfg["model"].values()}
        with FileLock(output.with_suffix(".lock")).acquire(blocking=False):
            return _evaluate(
                freeze.ROOT, split, list(cfg["model"]),
                th_gdino=cfg["model"]["gdino"]["ambang"], th_owlv2=cfg["model"]["owlv2"]["ambang"],
                text_th_gdino=cfg["pipeline"]["text_th_gdino"], translator_mode=cfg["pipeline"]["translator_mode"],
                use_resolver=cfg["pipeline"]["use_resolver"], strict=policy == "ketat", variant=variant,
                output=output, snapshots={m: freeze.snapshot(w) for m, w in cfg["model"].items()},
                lock_hash=lock_hash, plan=cfg["uji"],
            )
    if split != "validation":
        raise ValueError("Split tidak dikenal")
    return _evaluate(root, split, models, th_gdino=th_gdino, text_th_gdino=text_th_gdino,
                     th_owlv2=th_owlv2, use_resolver=use_resolver, translator_mode=translator_mode,
                     strict=strict, variant=variant, output=output, snapshots={}, lock_hash=None, plan=None)


def _evaluate(root, split, models, *, th_gdino, text_th_gdino, th_owlv2, use_resolver,
              translator_mode, strict, variant, output, snapshots, lock_hash, plan):
    if split == "test" and not lock_hash:
        raise ValueError("Kunci wajib untuk test")
    if output is not None and output.exists():
        raise FileExistsError(output)
    use_resolver = use_resolver or variant is not None
    if translator_mode == "gold" and split != "validation":
        raise ValueError("Diagnosis gold hanya untuk validasi")
    report = dict(split=split, translator=translator_mode, resolver=use_resolver, strict=strict,
                  variant=variant, th_gdino=th_gdino, text_th_gdino=text_th_gdino, th_owlv2=th_owlv2,
                  models={})
    img_map, ann_map, rows = _load_split_records(root, split)
    if lock_hash:
        if (len(rows) != plan["positif"] + plan["negatif"] or len(img_map) != plan["foto"]
                or len({r["query_id"] for r in rows}) != len(rows)
                or sum(r["tipe"] == "negatif" for r in rows) != plan["negatif"]):
            raise ValueError("Data uji berbeda dari rencana")
        report["sha256_kunci"] = lock_hash
        cache = output.parent / "prediksi"
        cache.mkdir(parents=True, exist_ok=True)
    print(f"=== EVALUASI SPLIT={split} ({len(rows)} kueri, translator={translator_mode}, resolver={use_resolver}, strict={strict}) ===")
    for model_name in models:
        records = []
        lat_model, lat_total = [], []
        for r in rows:
            fname = r["image"].strip()
            img_info = img_map[fname]
            img_path = root / split / "images" / fname
            gt_box = None
            if r["tipe"].strip() != "negatif":
                ann = ann_map[int(r["annotation_id"])]
                if ann["image_id"] != img_info["id"]:
                    raise ValueError(f"Anotasi tidak sesuai foto {fname}")
                gt_box = coco_ke_xyxy(ann["bbox"])
            def predict():
                with Image.open(img_path) as im:
                    return run_single_query(
                        im.convert("RGB"), r["teks_en_gold" if translator_mode == "gold" else "teks_id"], model_name,
                        th_gdino=th_gdino, text_th_gdino=text_th_gdino, th_owlv2=th_owlv2,
                        use_resolver=use_resolver, translator_mode=translator_mode, strict=strict, variant=variant,
                        snapshot_path=snapshots.get(model_name),
                    )

            if lock_hash:
                path = cache / f"{model_name}_{len(records):03d}.json"
                out = checkpoint(path, [lock_hash, model_name, r["query_id"]], predict)
            else:
                out = predict()
            lat_model.append(out["latency_model"])
            lat_total.append(out["latency_total"])
            records.append({
                **out,
                "image": fname,
                "query_id": r["query_id"],
                "teks_id": r["teks_id"],
                "annotation_id": r["annotation_id"],
                "tipe": r["tipe"].strip(),
                "pred_box": None if out["pred"] is None else out["pred"]["box"],
                "gt_box": gt_box,
                "W": img_info["width"],
                "H": img_info["height"],
            })

        summary = evaluasi_rekaman(records)
        report["models"][model_name] = dict(metrics=summary, records=records)
        acc, lo, hi = summary["acc1"]
        ch, ch_lo, ch_hi = summary["center_hit"]
        far, f_lo, f_hi = summary["far"]
        print(
            f"\n[{model_name}] pos={summary['n_pos']} neg={summary['n_neg']} | "
            f"Acc@1={acc:.3f} [{lo:.3f},{hi:.3f}] | Center-hit={ch:.3f} [{ch_lo:.3f},{ch_hi:.3f}] | "
            f"FAR={far:.3f} [{f_lo:.3f},{f_hi:.3f}] | "
            f"mIoU={summary['miou_e2e'][0]:.3f} | Jam tepat={summary['jam_exact_e2e'][0]:.3f} | "
            f"Jam +/-1={summary['jam_pm1_e2e'][0]:.3f} | "
            f"Median detektor={statistics.median(lat_model):.2f}s total={statistics.median(lat_total):.2f}s"
        )
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        destination = output.with_suffix(".part") if lock_hash else output
        with destination.open("w" if lock_hash else "x", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2, allow_nan=False)
        if lock_hash:
            output.hardlink_to(destination)
            destination.unlink()
    return report


def main():
    parser = argparse.ArgumentParser(description="Evaluasi pipeline Visual Grounding & Arah Jam", allow_abbrev=False)
    parser.add_argument("--root", type=Path, default=Path("dataset"))
    parser.add_argument("--split", choices=["pilot", "validation", "test"], default="pilot")
    parser.add_argument("--models", nargs="+", choices=["gdino", "owlv2", "yolov8"], default=["gdino", "owlv2"])
    parser.add_argument("--limit", type=int, default=5, help="Jumlah sampel untuk --split pilot")
    parser.add_argument("--th-gdino", type=float, default=0.25)
    parser.add_argument("--text-th-gdino", type=float, default=0.25)
    parser.add_argument("--th-owlv2", type=float, default=0.10)
    parser.add_argument("--resolver", action="store_true")
    parser.add_argument("--variant", choices=list("ABCD"),
                        help="A resolver + HSV + peringkat, B tambah templat, C tambah CLAHE, D tambah keduanya")
    parser.add_argument("--output", type=Path, help="Berkas JSON baru untuk konfigurasi, prediksi dan metrik")
    parser.add_argument("--strict", action="store_true",
                        help="Dengan --resolver, tolak kueri relasi jika acuan tidak ditemukan")
    language = parser.add_mutually_exclusive_group()
    language.add_argument("--use-opus-mt", action="store_true")
    language.add_argument("--gold", action="store_true", help="Jalankan teks Inggris acuan utuh pada validasi")
    parser.add_argument("--allow-test", action="store_true", help="Konfirmasi eksplisit untuk menjalankan evaluasi akhir test 1x")
    args = parser.parse_args()
    if args.split == "test":
        locked = argparse.ArgumentParser(description="Evaluasi terkunci tanpa opsi tambahan", allow_abbrev=False)
        locked.add_argument("--split", choices=["test"], required=True)
        locked.add_argument("--allow-test", action="store_true", required=True)
        locked.parse_args()
        return run_split_eval(args.root, "test", args.models, allow_test=True)
    if args.variant:
        if args.split == "pilot" or args.use_opus_mt or args.gold or "yolov8" in args.models:
            parser.error("--variant memerlukan kueri kamus validation/test dengan gdino atau owlv2")
        args.resolver = True
    if args.output and args.split == "pilot":
        parser.error("--output hanya untuk validation/test")
    if args.strict and (not args.resolver or args.split == "pilot" or "yolov8" in args.models):
        parser.error("--strict memerlukan --resolver pada split validation/test dengan gdino atau owlv2")

    if args.gold and (args.split != "validation" or args.resolver or "yolov8" in args.models):
        parser.error("--gold memerlukan --split validation tanpa resolver, dengan gdino atau owlv2")
    translator_mode = "gold" if args.gold else "opus_mt" if args.use_opus_mt else "kamus"
    if args.split == "pilot":
        run_pilot(args.root, args.models, limit=args.limit, translator_mode=translator_mode)
    else:
        run_split_eval(
            args.root, args.split, args.models,
            th_gdino=args.th_gdino, text_th_gdino=args.text_th_gdino, th_owlv2=args.th_owlv2,
            use_resolver=args.resolver, translator_mode=translator_mode, strict=args.strict,
            variant=args.variant, output=args.output,
        )


if __name__ == "__main__":
    main()
