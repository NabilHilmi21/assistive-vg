"""Ringkas satu evaluasi test yang sudah selesai tanpa menjalankan model."""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import freeze
from calibrate import grouped
from eval import _load_split_records
from src.geometry import arah_jam, coco_ke_xyxy, hitung_iou, is_center_hit
from src.metrics import evaluasi_rekaman
from src.validation import ROOT, read_csv

RESULT = Path("results/test_final/hasil.json")


def check_settings(report, cfg, digest):
    models, pipeline = cfg["model"], cfg["pipeline"]
    expected = dict(split="test", sha256_kunci=digest, translator=pipeline["translator_mode"],
                    resolver=pipeline["use_resolver"], text_th_gdino=pipeline["text_th_gdino"],
                    th_gdino=models["gdino"]["ambang"], th_owlv2=models["owlv2"]["ambang"])
    if (report["models"].keys() != models.keys() or any(report[k] != v for k,v in expected.items())
            or any(m["varian"] != report["variant"] or (m["kebijakan"] == "ketat") != report["strict"]
                   for m in models.values())):
        raise ValueError("Konfigurasi evaluasi tidak cocok dengan kunci")


def classify(row):
    gt, box = row["gt_box"], row["pred_box"]
    if gt is None:
        return dict(hasil="alarm palsu" if box else "ditolak benar", iou=None, pusat_tepat=None, jam_gt=None)
    iou = hitung_iou(box, gt) if box else 0.
    return dict(hasil="terlewat" if not box else "tepat" if iou >= .5 else "salah lokasi",
                iou=iou, pusat_tepat=bool(box and is_center_hit(box, gt)),
                jam_gt=arah_jam(gt, row["W"], row["H"]))


def summarize(model, rows):
    counts = Counter(r["hasil"] for r in rows)
    metrics = evaluasi_rekaman(rows)
    return dict(model=model, split="test", positif=metrics["n_pos"], negatif=metrics["n_neg"],
                tepat=counts["tepat"], salah_lokasi=counts["salah lokasi"], terlewat=counts["terlewat"],
                alarm=counts["alarm palsu"], ditolak_benar=counts["ditolak benar"],
                **{k:metrics[k][0] for k in ("acc1", "far", "miou_e2e", "center_hit",
                                            "jam_exact_e2e", "jam_pm1_e2e")})


def details(records, queries, photos, annotations, meta):
    rows = []
    for r, q in zip(records, queries, strict=True):
        name = q["image"]
        im = photos[name]
        gt = None
        if q["tipe"] != "negatif":
            ann = annotations[int(q["annotation_id"])]
            if ann["image_id"] != im["id"]:
                raise ValueError("Target COCO tidak cocok")
            gt = list(coco_ke_xyxy(ann["bbox"]))
        pred = r["pred"]
        box = pred["box"] if pred else None
        keys = ("query_id", "image", "tipe", "teks_id", "annotation_id")
        if (any(r[k] != q[k] for k in keys) or r["gt_box"] != gt or r["pred_box"] != box
                or (r["W"],r["H"]) != (im["width"],im["height"])
                or r["arah_jam"] != (arah_jam(box,r["W"],r["H"]) if box else None)):
            raise ValueError(f"Rekaman tidak sesuai {q['query_id']}")
        rows.append(dict(**{k:q[k] for k in keys},
                         **{k:meta[name][k] for k in ("video_id","pencahayaan","kepadatan","kecerahan")},
                         W=r["W"], H=r["H"], gt_box=gt, pred_box=box, arah_jam=r["arah_jam"],
                         skor=pred["score"] if pred else None, **classify(r)))
    return rows


def run(output):
    if not RESULT.exists():
        raise FileNotFoundError("Tunggu sampai hasil evaluasi lengkap tersedia")
    cfg = freeze.verify()
    data = json.loads(RESULT.read_text(encoding="utf8"))
    check_settings(data, cfg, freeze.digest(freeze.LOCK))
    photos, annotations, queries = _load_split_records(ROOT, "test")
    meta = {r["image"]:r for r in read_csv(ROOT/"metadata.csv") if r["split"] == "test"}
    if len({q["query_id"] for q in queries}) != 250 or len(queries)!=250 or len(meta)!=50:
        raise ValueError("Ukuran data berbeda")
    table, metrics, all_rows = [], [], []
    for model, result in data["models"].items():
        rows = details(result["records"], queries, photos, annotations, meta)
        if json.loads(json.dumps(evaluasi_rekaman(rows))) != result["metrics"]:
            raise ValueError(f"Metrik tidak cocok {model}")
        table.append(summarize(model,rows))
        info = dict(model=model, split="test")
        metrics.extend(grouped(rows,info))
        all_rows.extend(dict(**info, **r) for r in rows)
    print("Foto di bawah 40, tetap dinilai",Counter(r["pencahayaan"] for r in meta.values()
                                                    if float(r["kecerahan"])<40))
    files = {"ringkasan": table, "metrik": metrics, "per_kueri": all_rows}
    output.mkdir(parents=True, exist_ok=True)
    for name, rows in files.items():
        with (output/f"{name}.csv").open("x", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f,fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
    for row in table:
        print(row)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=RESULT.parent)
    run(parser.parse_args().output)
