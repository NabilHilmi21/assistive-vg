"""Pemeriksaan QC otomatis untuk dataset, metadata.csv, COCO JSON, dan queries.csv.

Pemakaian:
    python scripts/qc_dataset.py [--root dataset]
"""
import argparse
import csv
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2

SPLITS = ("validation", "test")
CAHAYA = ("terang", "redup", "kontras")
KEPADATAN = ("renggang", "sedang", "padat")
TIPE_KUERI = ("nama_benda", "atribut", "relasi", "negatif")
ATRIBUT_WARNA = {
    "biru", "hitam", "oranye", "putih", "gelap", "bening", "transparan",
    "merah", "kuning", "cokelat", "coklat", "abu",
}
COCO_MAP = {"validation": "annotations_val.json", "test": "annotations_test.json"}
META_KOLOM = ["image", "video_id", "split", "lokasi", "pencahayaan", "kepadatan", "kecerahan", "catatan"]
QUERY_KOLOM = ["query_id", "image", "split", "tipe", "teks_id", "teks_en_gold", "annotation_id", "bbox_gt", "catatan"]


def _kategori_dasar(nama):
    bagian = nama.strip().lower().replace(" ", "_").split("_")
    while len(bagian) > 1 and bagian[-1] in ATRIBUT_WARNA:
        bagian.pop()
    return "_".join(bagian)


def _norm_id(val):
    s = (val or "").strip()
    if s.endswith(".0") and s[:-2].isdigit():
        return s[:-2]
    return s


def _negatif_bocor(teks_id, img_anns):
    kata = teks_id.strip().lower().replace(" ", "_")
    if not kata:
        return False
    ada_exact = {a["cat"].strip().lower() for a in img_anns}
    if kata in ada_exact:
        return True
    bagian = kata.split("_")
    # Jika kueri negatif menyebut warna/atribut (mis. "gelas merah"), jangan samakan dgn "gelas_biru"
    if bagian[-1] in ATRIBUT_WARNA:
        return False
    ada_dasar = {_kategori_dasar(a["cat"]) for a in img_anns}
    return kata in ada_dasar or any(
        d == kata or kata.startswith(f"{d}_") or d.startswith(f"{kata}_") for d in ada_dasar
    )


def _cek_gambar_dan_metadata(root, errors, warnings):
    meta = root / "metadata.csv"
    rows = []
    if meta.exists() and meta.stat().st_size > 0:
        with open(meta, newline="", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            if reader.fieldnames != META_KOLOM:
                errors.append(f"Kolom metadata.csv harus {META_KOLOM}, ditemukan {reader.fieldnames}")
            else:
                rows = list(reader)
    else:
        warnings.append("metadata.csv belum ada atau kosong.")

    disk_imgs = {}
    for s in SPLITS:
        img_dir = root / s / "images"
        for p in sorted(img_dir.glob("*.jpg")) if img_dir.exists() else []:
            disk_imgs[(s, p.name)] = p
            im = cv2.imread(str(p))
            if im is None:
                errors.append(f"Gagal membaca gambar: {p}")
                continue
            h, w = im.shape[:2]
            if h >= w:
                errors.append(f"Gambar PORTRAIT/persegi ({w}x{h}), wajib landscape: {s}/{p.name}")
            if max(w, h) > 1280:
                warnings.append(f"Sisi terpanjang > 1280 px ({w}x{h}): {s}/{p.name}")

    meta_keys = set()
    vid_splits = defaultdict(set)
    vid_frames = Counter()
    cahaya_vals = defaultdict(list)
    counts = Counter()

    for idx, r in enumerate(rows, 2):
        img = (r.get("image") or "").strip()
        vid = (r.get("video_id") or "").strip()
        sp = (r.get("split") or "").strip()
        cahaya = (r.get("pencahayaan") or "").strip()
        padat = (r.get("kepadatan") or "").strip()
        cerah_s = (r.get("kecerahan") or "").strip()
        if not img or not vid or sp not in SPLITS:
            errors.append(f"metadata.csv baris {idx}: kolom wajib kosong/split tidak valid ({sp}/{img})")
            continue
        if cahaya not in CAHAYA:
            errors.append(f"metadata.csv baris {idx}: pencahayaan tidak valid '{cahaya}'")
        if padat not in KEPADATAN:
            errors.append(f"metadata.csv baris {idx}: kepadatan tidak valid '{padat}'")

        key = (sp, img)
        if key in meta_keys:
            errors.append(f"metadata.csv duplikat entri: {sp}/{img}")
            continue
        meta_keys.add(key)
        vid_splits[vid].add(sp)
        vid_frames[(sp, vid)] += 1
        counts[(sp, cahaya)] += 1
        try:
            cerah = float(cerah_s)
            if not math.isfinite(cerah):
                raise ValueError
            cahaya_vals[cahaya].append(cerah)
        except ValueError:
            errors.append(f"Nilai kecerahan tidak valid untuk {img}: '{cerah_s}'")
        if key not in disk_imgs:
            errors.append(f"Baris metadata tanpa file gambar: {sp}/{img}")

    for key in sorted(disk_imgs.keys() - meta_keys):
        errors.append(f"File gambar belum tercatat di metadata.csv: {key[0]}/{key[1]}")
    for vid, sp in sorted(vid_splits.items()):
        if len(sp) > 1:
            errors.append(f"Kebocoran lintas split! video_id '{vid}' muncul di {sorted(sp)}")
    for (sp, vid), n in sorted(vid_frames.items()):
        if n < 4:
            warnings.append(f"Jumlah foto sedikit ({n} < 4) pada {sp}/{vid}")
    if cahaya_vals.get("terang") and cahaya_vals.get("redup"):
        if min(cahaya_vals["terang"]) <= max(cahaya_vals["redup"]):
            warnings.append(
                f"Kecerahan terang (min={min(cahaya_vals['terang']):.1f}) dan redup "
                f"(max={max(cahaya_vals['redup']):.1f}) tumpang tindih."
            )
    return disk_imgs, counts, dict(cahaya_vals)


def _cek_coco(root, disk_imgs, errors):
    coco_idx = {}
    for sp, fname in COCO_MAP.items():
        path = root / sp / fname
        if not path.exists():
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8-sig"))
        except (OSError, json.JSONDecodeError) as e:
            errors.append(f"{fname}: gagal membaca JSON ({e})")
            continue
        if not isinstance(data, dict) or not all(isinstance(data.get(k), list) for k in ("images", "categories", "annotations")):
            errors.append(f"{fname}: struktur COCO harus dict dengan list images/categories/annotations")
            continue

        cats = {}
        for c in data["categories"]:
            if isinstance(c, dict) and "id" in c and isinstance(c.get("name"), str):
                cats[c["id"]] = c["name"]

        imgs = {}
        seen_names = set()
        for im in data["images"]:
            if not isinstance(im, dict) or "id" not in im or not isinstance(im.get("file_name"), str):
                errors.append(f"{fname}: entri images tidak lengkap: {im}")
                continue
            if im["id"] in imgs:
                errors.append(f"{fname}: duplikat image id {im['id']}")
                continue
            bname = Path(im["file_name"]).name
            p = disk_imgs.get((sp, bname))
            if p is None:
                errors.append(f"{fname}: file_name '{im['file_name']}' tidak ada di {sp}/images/")
                continue
            iw, ih = im.get("width"), im.get("height")
            actual = cv2.imread(str(p))
            if not isinstance(iw, (int, float)) or not isinstance(ih, (int, float)) or iw <= 0 or ih <= 0:
                errors.append(f"{fname}: width/height tidak valid pada {bname}")
                continue
            if actual is not None and (int(iw), int(ih)) != (actual.shape[1], actual.shape[0]):
                errors.append(
                    f"{fname}: ukuran {bname} di JSON ({iw}x{ih}) tidak cocok dengan gambar asli "
                    f"({actual.shape[1]}x{actual.shape[0]})"
                )
            imgs[im["id"]] = {**im, "_name": bname}
            seen_names.add(bname)

        for _, fname_disk in sorted(k for k in disk_imgs if k[0] == sp):
            if fname_disk not in seen_names:
                errors.append(f"{fname}: gambar di disk '{fname_disk}' belum ada di COCO JSON")

        anns_by_id = {}
        anns_by_img = defaultdict(list)
        for ann in data["annotations"]:
            if not isinstance(ann, dict) or "id" not in ann or "image_id" not in ann:
                errors.append(f"{fname}: entri annotation tidak lengkap: {ann}")
                continue
            aid_s = str(ann["id"])
            if aid_s in anns_by_id:
                errors.append(f"{fname}: duplikat annotation id {aid_s}")
                continue
            im = imgs.get(ann["image_id"])
            if im is None:
                errors.append(f"{fname}: annotation {aid_s} menunjuk image_id tidak ada/tidak valid")
                continue
            bbox = ann.get("bbox")
            if not isinstance(bbox, list) or len(bbox) != 4 or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in bbox):
                errors.append(f"{fname}: bbox tidak valid pada annotation {aid_s}: {bbox}")
                continue
            x, y, w, h = bbox
            if w <= 0 or h <= 0 or x < 0 or y < 0 or x + w > im["width"] + 1 or y + h > im["height"] + 1:
                errors.append(f"{fname}: bbox di luar batas/non-positif pada annotation {aid_s} ({bbox})")
            cat_name = cats.get(ann.get("category_id"), "")
            if not cat_name:
                errors.append(f"{fname}: category_id tidak dikenal pada annotation {aid_s}")
            info = {"id": ann["id"], "image": im["_name"], "cat": cat_name, "bbox": bbox}
            anns_by_id[aid_s] = info
            anns_by_img[im["_name"]].append(info)

        coco_idx[sp] = {"by_id": anns_by_id, "by_img": anns_by_img}
    return coco_idx


def _cek_queries(root, disk_imgs, coco_idx, errors, warnings):
    qpath = root / "queries.csv"
    if not qpath.exists():
        return
    with open(qpath, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != QUERY_KOLOM:
            errors.append(f"Kolom queries.csv harus {QUERY_KOLOM}, ditemukan {reader.fieldnames}")
            return
        seen_qid = set()
        for idx, row in enumerate(reader, 2):
            qid = (row.get("query_id") or "").strip()
            img = (row.get("image") or "").strip()
            sp = (row.get("split") or "").strip()
            tipe = (row.get("tipe") or "").strip()
            teks_id = (row.get("teks_id") or "").strip()
            teks_en = (row.get("teks_en_gold") or "").strip()
            aid = _norm_id(row.get("annotation_id"))
            bbox_gt = (row.get("bbox_gt") or "").strip()

            if not qid or qid in seen_qid:
                errors.append(f"queries.csv baris {idx}: query_id kosong/duplikat '{qid}'")
            seen_qid.add(qid)
            if tipe not in TIPE_KUERI:
                errors.append(f"queries.csv {qid}: tipe tidak valid '{tipe}'")
                continue
            if not teks_id or not teks_en:
                errors.append(f"queries.csv {qid}: teks_id atau teks_en_gold kosong")
            if (sp, img) not in disk_imgs:
                errors.append(f"queries.csv {qid}: {sp}/{img} tidak ditemukan di disk")
                continue
            if sp not in coco_idx:
                errors.append(f"queries.csv {qid}: file COCO {COCO_MAP.get(sp)} belum ada untuk validasi")
                continue

            by_id = coco_idx[sp]["by_id"]
            img_anns = coco_idx[sp]["by_img"].get(img, [])
            if tipe == "negatif":
                if aid or bbox_gt:
                    errors.append(f"queries.csv {qid}: kueri negatif harus kosong annotation_id & bbox_gt-nya")
                if _negatif_bocor(teks_id, img_anns):
                    errors.append(f"queries.csv {qid}: negatif '{teks_id}' justru ada di {img}")
                continue

            if aid not in by_id or by_id[aid]["image"] != img:
                errors.append(f"queries.csv {qid}: annotation_id '{aid}' tidak cocok untuk {img}")
                continue
            if not bbox_gt:
                warnings.append(f"queries.csv {qid}: bbox_gt kosong (disarankan diisi x,y,w,h sebagai cadangan)")
            else:
                try:
                    gt_vals = [float(v) for v in bbox_gt.split(",")]
                    if len(gt_vals) != 4 or not all(math.isfinite(v) for v in gt_vals) or any(
                        abs(a - b) > 1.0 for a, b in zip(gt_vals, by_id[aid]["bbox"])
                    ):
                        errors.append(f"queries.csv {qid}: bbox_gt '{bbox_gt}' tidak cocok dengan COCO {by_id[aid]['bbox']}")
                except ValueError:
                    errors.append(f"queries.csv {qid}: format bbox_gt tidak valid '{bbox_gt}'")

            dasar = _kategori_dasar(by_id[aid]["cat"])
            sejenis = [a for a in img_anns if _kategori_dasar(a["cat"]) == dasar]
            if tipe == "atribut" and len({a["cat"].strip().lower() for a in sejenis}) < 2:
                warnings.append(
                    f"queries.csv {qid} (atribut): '{img}' belum punya >= 2 '{dasar}' dengan atribut berbeda (kurang distractor)"
                )
            elif tipe == "relasi" and len(sejenis) < 2:
                warnings.append(
                    f"queries.csv {qid} (relasi): '{img}' hanya punya {len(sejenis)} instans '{dasar}' (kurang distractor)"
                )
            elif tipe == "nama_benda" and len(sejenis) >= 2:
                warnings.append(
                    f"queries.csv {qid} (nama_benda): '{img}' punya {len(sejenis)} instans '{dasar}' (annotation_id tunggal jadi ambigu)"
                )


def periksa_dataset(root="dataset"):
    root = Path(root)
    errors, warnings = [], []
    disk_imgs, counts, cahaya_vals = _cek_gambar_dan_metadata(root, errors, warnings)
    coco_idx = _cek_coco(root, disk_imgs, errors)
    _cek_queries(root, disk_imgs, coco_idx, errors, warnings)
    return {"errors": errors, "warnings": warnings, "counts": counts, "cahaya": cahaya_vals}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", default="dataset")
    args = ap.parse_args()
    res = periksa_dataset(args.root)
    print("Ringkasan foto (split, pencahayaan):", dict(sorted(res["counts"].items())))
    for k, vals in sorted(res["cahaya"].items()):
        print(f"  kecerahan {k}: n={len(vals)}, min={min(vals):.1f}, max={max(vals):.1f}")
    for w in res["warnings"]:
        print(f"PERINGATAN: {w}")
    for e in res["errors"]:
        print(f"ERROR: {e}")
    sys.exit(1 if res["errors"] else 0)
