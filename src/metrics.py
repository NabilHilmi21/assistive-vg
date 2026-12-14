"""Metrik evaluasi objektif, Wilson 95% CI, bootstrap CI kontinu, dan kecerahan citra."""
import math
import random
import numpy as np

from src.geometry import arah_jam, hitung_iou, is_center_hit, selisih_jam


def hitung_kecerahan(image):
    """Rata-rata skala abu-abu 0..255 pada PIL.Image (tanpa guardrail pada evaluasi kuantitatif)."""
    return float(np.asarray(image.convert("L"), dtype=np.float32).mean())


def wilson_ci(k, n, z=1.96):
    """Interval kepercayaan Wilson 95% untuk proporsi biner (kembalikan p, low, high)."""
    if n <= 0:
        return (0.0, 0.0, 0.0)
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return (p, max(0.0, center - half), min(1.0, center + half))


def bootstrap_ci(values, n_boot=1000, seed=42):
    """Mean dan 95% percentile bootstrap CI untuk metrik kontinu (mIoU, latency)."""
    if not values:
        return (0.0, 0.0, 0.0)
    vals = [float(v) for v in values]
    mean_v = sum(vals) / len(vals)
    if len(vals) == 1:
        return (mean_v, mean_v, mean_v)
    rng = random.Random(seed)
    n = len(vals)
    means = sorted(sum(vals[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    lo = means[int(0.025 * (n_boot - 1))]
    hi = means[int(0.975 * (n_boot - 1))]
    return (mean_v, lo, hi)


def _clock_match(pred_jam, gt_jam):
    diff = selisih_jam(pred_jam, gt_jam)
    exact = diff == 0
    # Jika salah satu 0 ('tepat di tengah') dan lainnya 1..12, diff adalah None -> pm1 dianggap salah
    pm1 = diff is not None and diff <= 1
    return exact, pm1


def evaluasi_rekaman(records):
    """Hitung ringkasan metrik untuk daftar hasil prediksi.

    Setiap item berisi: tipe, pred_box (tuple/None), gt_box (tuple/None), W, H.
    """
    pos = [r for r in records if r["tipe"] != "negatif"]
    neg = [r for r in records if r["tipe"] == "negatif"]

    n_pos = len(pos)
    acc1_hits = 0
    ch_hits = 0
    ious_e2e = []
    ious_cond = []
    jam_exact_e2e = 0
    jam_pm1_e2e = 0
    jam_iou_pair = [0, 0, 0]  # [n, exact, pm1]
    jam_ch_pair = [0, 0, 0]

    for r in pos:
        pb, gb, w, h = r["pred_box"], r["gt_box"], r["W"], r["H"]
        if pb is None:
            ious_e2e.append(0.0)
            continue

        iou = hitung_iou(pb, gb)
        ch = is_center_hit(pb, gb)
        ious_e2e.append(iou)
        ious_cond.append(iou)

        exact, pm1 = _clock_match(arah_jam(pb, w, h), arah_jam(gb, w, h))
        jam_exact_e2e += int(exact)
        jam_pm1_e2e += int(pm1)

        if iou >= 0.5:
            acc1_hits += 1
            jam_iou_pair[0] += 1
            jam_iou_pair[1] += int(exact)
            jam_iou_pair[2] += int(pm1)
        if ch:
            ch_hits += 1
            jam_ch_pair[0] += 1
            jam_ch_pair[1] += int(exact)
            jam_ch_pair[2] += int(pm1)

    n_neg = len(neg)
    fa_count = sum(1 for r in neg if r["pred_box"] is not None)

    return {
        "n_pos": n_pos,
        "n_neg": n_neg,
        "acc1": wilson_ci(acc1_hits, n_pos),
        "center_hit": wilson_ci(ch_hits, n_pos),
        "miou_e2e": bootstrap_ci(ious_e2e),
        "miou_cond": bootstrap_ci(ious_cond),
        "jam_exact_e2e": wilson_ci(jam_exact_e2e, n_pos),
        "jam_pm1_e2e": wilson_ci(jam_pm1_e2e, n_pos),
        "jam_exact_cond_iou": wilson_ci(jam_iou_pair[1], jam_iou_pair[0]),
        "jam_pm1_cond_iou": wilson_ci(jam_iou_pair[2], jam_iou_pair[0]),
        "jam_exact_cond_ch": wilson_ci(jam_ch_pair[1], jam_ch_pair[0]),
        "jam_pm1_cond_ch": wilson_ci(jam_ch_pair[2], jam_ch_pair[0]),
        "far": wilson_ci(fa_count, n_neg),
    }
