"""Geometri arah jam ternormalisasi, IoU, Center-hit, dan jarak heuristik."""
import math


def arah_jam(box, W, H, dead_zone=0.10):
    """Konversi box=(x0, y0, x1, y1) piksel ke arah jam 1..12, atau 0 ('tepat di tengah')."""
    if W <= 0 or H <= 0:
        raise ValueError("W dan H harus > 0")
    xc, yc = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    dx, dy = (xc - W / 2) / W, (H / 2 - yc) / H  # normalisasi rasio aspek; Y dibalik
    if math.hypot(dx, dy) < dead_zone:
        return 0
    theta = math.degrees(math.atan2(dx, dy)) % 360
    jam = int(theta / 30 + 0.5) % 12  # round half up
    return 12 if jam == 0 else jam


def selisih_jam(a, b):
    """Error melingkar sektor 1..12; kembalikan None jika salah satu 0 ('tepat di tengah')."""
    if a == 0 or b == 0:
        return 0 if a == b else None
    d = abs(a - b) % 12
    return min(d, 12 - d)


def format_arah_jam(jam):
    """Format angka arah jam menjadi frasa Bahasa Indonesia untuk TTS/UI."""
    return "tepat di tengah" if jam == 0 else f"arah jam {jam}"


def coco_ke_xyxy(bbox):
    """Konversi bounding box COCO [x, y, w, h] ke [x0, y0, x1, y1]."""
    x, y, w, h = bbox
    return (float(x), float(y), float(x + w), float(y + h))


def hitung_iou(box_a, box_b):
    """Hitung Intersection over Union untuk dua box [x0, y0, x1, y1]."""
    ix0, iy0 = max(box_a[0], box_b[0]), max(box_a[1], box_b[1])
    ix1, iy1 = min(box_a[2], box_b[2]), min(box_a[3], box_b[3])
    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, box_a[2] - box_a[0]) * max(0.0, box_a[3] - box_a[1])
    area_b = max(0.0, box_b[2] - box_b[0]) * max(0.0, box_b[3] - box_b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


def is_center_hit(pred_box, gt_box):
    """True jika pusat pred_box berada di dalam atau tepat pada tepi gt_box."""
    px = (pred_box[0] + pred_box[2]) / 2
    py = (pred_box[1] + pred_box[3]) / 2
    return gt_box[0] <= px <= gt_box[2] and gt_box[1] <= py <= gt_box[3]


def estimasi_jarak(box, W, H):
    """Hitung heuristik jarak kasar: baseline proposal (rasio luas) vs posisi bawah (y_max/H)."""
    if W <= 0 or H <= 0:
        raise ValueError("W dan H harus > 0")
    bw = max(0.0, box[2] - box[0])
    bh = max(0.0, box[3] - box[1])
    area_ratio = (bw * bh) / (W * H)
    y_max_ratio = max(0.0, min(1.0, box[3] / H))

    jarak_area = "dekat" if area_ratio >= 0.08 else ("sedang" if area_ratio >= 0.02 else "jauh")
    # Sudut kamera meja 45-60 derajat: tepi bawah kotak lebih dekat ke tepi bawah citra = lebih dekat ke pengguna
    jarak_ymax = "dekat" if y_max_ratio >= 0.65 else ("sedang" if y_max_ratio >= 0.38 else "jauh")
    return {
        "area_ratio": area_ratio,
        "jarak_area": jarak_area,
        "y_max_ratio": y_max_ratio,
        "jarak_ymax": jarak_ymax,
    }
