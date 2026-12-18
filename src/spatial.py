"""Filter head noun dan rule-based spatial resolver untuk kueri relasi."""
import math
import re

HEAD_SYNONYMS = {
    "glasses": {"glasses", "eyeglasses", "sunglasses"},
    "keys": {"key", "keys", "keychain"},
    "box": {"box", "tissue box"},
    "notes": {"notes", "sticky notes", "note"},
    "phone": {"phone", "cell phone", "smartphone"},
    "mouse": {"mouse", "computer mouse"},
}


def filter_head_noun(detections, head_noun, *, watch_alias=False):
    """Cocokkan kata utuh. Opsi watch_alias mengaktifkan padanan jam tangan sejak tahap 16A."""
    if not head_noun:
        return list(detections)
    target_words = HEAD_SYNONYMS.get(head_noun.lower(), {head_noun.lower()})
    if watch_alias and head_noun.lower() in {"watch", "wristwatch"}:
        target_words = {"watch", "wristwatch"}
    kept = []
    for det in detections:
        lbl = det["label"].lower().strip()
        if any(re.search(rf"\b{re.escape(w)}\b", lbl) for w in target_words):
            kept.append(det)
    return kept


def pilih_top1(detections):
    """Pilih deteksi skor tertinggi, atau None bila kosong (abstention)."""
    if not detections:
        return None
    return max(detections, key=lambda d: d["score"])


def _center(box):
    return ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)


def _horiz_overlap_ratio(box_a, box_b):
    inter_w = max(0.0, min(box_a[2], box_b[2]) - max(box_a[0], box_b[0]))
    w_a = max(1e-6, box_a[2] - box_a[0])
    return inter_w / w_a


def resolve_spatial(target_dets, ref_dets, relasi, W, H, *, strict=False):
    """Pilih kandidat target terbaik berdasar posisi relatif terhadap objek referensi Top-1.

    Tanpa acuan, mode bawaan memakai target Top-1. Mode strict menolak kueri relasi itu.
    Dengan acuan, kedua mode menolak jika semua target gagal memenuhi relasi.
    """
    if not target_dets:
        return None
    ref = pilih_top1(ref_dets)
    if strict and relasi and ref is None:
        return None
    if ref is None or not relasi:
        return pilih_top1(target_dets)

    rb = ref["box"]
    rx, ry = _center(rb)
    valid = []

    for det in target_dets:
        tb = det["box"]
        tx, ty = _center(tb)
        dist = math.hypot((tx - rx) / W, (ty - ry) / H)

        if relasi == "left" and tx < rx:
            # Utamakan skor tinggi dan jarak wajar di sebelah kiri referensi
            rank = det["score"] - 0.15 * dist
            valid.append((rank, det))
        elif relasi == "right" and tx > rx:
            rank = det["score"] - 0.15 * dist
            valid.append((rank, det))
        elif relasi == "on_top":
            # Sudut kamera 45-60 derajat: 'di atas' ditandai irisan horizontal / di dalam rentang X referensi
            overlap_x = _horiz_overlap_ratio(tb, rb)
            within_x = rb[0] <= tx <= rb[2]
            within_y = tb[3] <= rb[3] + 0.10 * (rb[3] - rb[1]) and ty <= rb[3]
            if (overlap_x >= 0.25 or within_x) and within_y:
                rank = det["score"] + 0.20 * overlap_x
                valid.append((rank, det))
        elif relasi == "below" and ty > ry:
            rank = det["score"] - 0.15 * dist
            valid.append((rank, det))
        elif relasi == "near":
            rank = det["score"] - 0.35 * dist
            valid.append((rank, det))

    if valid:
        return max(valid, key=lambda item: item[0])[1]
    # Untuk relasi ketat (left/right/on_top/below), abstention jika tak ada kandidat sesuai arah;
    # kecuali 'near' yang sudah menampung semua kandidat.
    return None
