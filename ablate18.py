"""Ablasi 18A-D. Jalankan python ablate18.py untuk validasi, tambah --report setelah benchmark."""
import argparse
import csv
import json
import math
import statistics
from collections import Counter
from pathlib import Path

from PIL import Image

import benchmark
import freeze
from benchmark18 import OUTPUT, SETTINGS, SYSTEMS
from src.ablation_metrics import summarize
from src.extension18 import cascade, dominant
from src.geometry import arah_jam, hitung_iou
from src.pipeline import select_candidate
from src.validation import ROOT, load_candidates, read_csv

MODES = ("kalibrasi", "silang_video")
PAIRS = [("gdino_v1", "gdino_dominan"), ("owl_v1", "cascade")]


def write_csv(file, rows):
    with file.open("x", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def outcome(gt, box):
    if gt is None:
        return "alarm palsu" if box else "ditolak benar"
    if box is None:
        return "tidak ditemukan"
    return "tepat" if hitung_iou(box, gt) >= .5 else "salah lokasi"


def decisions(rgb, text, fixed, extra):
    for key, pred in {**fixed, **extra}.items():
        yield key, pred, "langsung", None, {}
    for key, source in [("gdino_v1_warna", "gdino_v1"), ("gdino_dominan", "gdino_ketat")]:
        pred, fractions = dominant(rgb, text, fixed[source])
        route = "tolak warna" if fractions and not pred else "lolos warna" if fractions else "tanpa verifikasi warna"
        yield key, pred, route, None, fractions
    for key, verify, limit in [("tanpa_konfirmasi", False, .5), ("tanpa_iou", True, 0.), ("cascade", True, .5)]:
        pred, route, overlap = cascade(fixed.__getitem__, verify=verify, min_iou=limit)
        yield key, pred, route, overlap, {}


def replay():
    if not __debug__:
        raise RuntimeError("Perlu pemeriksaan integritas aktif")
    src = freeze.SOURCE
    original = read_csv(src / "per_kueri.csv")
    if any(r["split"] != "validation" for r in original):
        raise ValueError("Sumber bukan validasi")
    saved = {(r["model"], r["varian"], r["kebijakan"], r["aturan"], r["mode"], r["query_id"]): r
             for r in original}
    folds = {(r["model"], r["varian"], r["kebijakan"], r["aturan"], r["video_disisihkan"]): float(r["ambang"])
             for r in read_csv(src / "silang_video.csv") if r["split"] == "validation"}
    if len(saved) != 3840 or len(original) != len(saved) or len(folds) != 128:
        raise ValueError("Sumber validasi tidak lengkap")
    rows, owl = load_candidates("owlv2")
    gd_rows, gd = load_candidates("gdino")
    data = {"owlv2": owl, "gdino": gd}
    records = []
    for i, row in enumerate(rows):
        qid = row["query_id"]
        if row["split"] != "validation" or qid != gd_rows[i]["query_id"]:
            raise ValueError(qid)
        with Image.open(ROOT / "validation/images" / row["image"]) as im:
            rgb = im.convert("RGB")
        text = row["teks_id"]
        gt = row["gt_box"]

        def predict(d, t, strict):
            return select_candidate(rgb, text, d["targets"], d["references"], t, strict)

        for mode in MODES:
            fixed, thresholds = {}, {}
            for key, (model, variant, strict, t) in SETTINGS.items():
                rule = "far_maks_5" if key == "owl_A" else "utama"
                spec = model, variant, "ketat" if strict else "fallback", rule
                if mode == "silang_video":
                    t = folds[(*spec, row["video_id"])]
                prior = saved[(*spec, mode, qid)]
                p = predict(data[model][variant][i], t, strict)
                box = p["box"] if p else None
                if (t != float(prior["ambang"]) or box != json.loads(prior["box"] or "null")
                        or (p["score"] if p else None) != json.loads(prior["skor"] or "null")
                        or outcome(gt, box) != prior["hasil"]):
                    raise ValueError(f"Rekonstruksi berbeda {qid} {mode} {key}")
                fixed[key], thresholds[key] = p, t
            # Kontrol berpasangan untuk memisahkan efek aturan acuan dan perubahan ambang.
            extra = dict(gdino_ketat_ambang_v1=predict(gd["C"][i], thresholds["gdino_v1"], True),
                         gdino_fallback_ambang_ketat=predict(gd["C"][i], thresholds["gdino_ketat"], False))
            for name, pred, route, overlap, fractions in decisions(rgb, text, fixed, extra):
                box = pred["box"] if pred else None
                keys = ("split", "query_id", "image", "video_id", "pencahayaan", "kepadatan",
                        "tipe", "teks_id", "annotation_id", "W", "H")
                records.append(dict(sistem=name, mode=mode, **{k: row[k] for k in keys},
                                    **{"ambang_" + k:v for k,v in thresholds.items()},
                                    gt_box=gt, pred_box=box, skor=pred["score"] if pred else None,
                                    hasil=outcome(gt, box), jalur=route, iou_konfirmasi=overlap,
                                    iou=hitung_iou(box, gt) if box and gt else 0 if gt else None,
                                    jam=arah_jam(box, *rgb.size) if box else None,
                                    jam_gt=arah_jam(gt, *rgb.size) if gt else None,
                                    **{c:fractions.get(c) for c in ("merah", "oranye", "biru")}))
    return records


def counts(records):
    groups = {}
    for r in records:
        for video in ["semua", r["video_id"]]:
            key = r["mode"], r["sistem"], video
            groups.setdefault(key, Counter())[r["hasil"]] += 1
    rows = []
    for (mode, name, video), c in groups.items():
        alarms, hits = c["alarm palsu"], c["tepat"]
        neg = alarms + c["ditolak benar"]
        pos = c.total() - neg
        if (pos, neg) != ((40,20) if video == "semua" else (10,5)):
            raise ValueError("Ukuran kelompok tidak sesuai")
        rows.append(dict(mode=mode, sistem=name, split="validation", video_id=video,
                         positif=pos, negatif=neg, tepat=hits, salah_lokasi=c["salah lokasi"],
                         abstensi_positif=c["tidak ditemukan"], alarm=alarms,
                         acc1=hits/pos, far=alarms/neg))
    return rows


def assess(rows, baseline, candidate):
    """Syarat kenaikan pada kedua mode, dengan bukti dari lebih dari satu video."""
    for mode in MODES:
        def by_video(name):
            return {r["video_id"]:r for r in rows if r["video_id"] != "semua"
                    and r["mode"] == mode and r["sistem"] == name}
        old, new = by_video(baseline), by_video(candidate)
        if old.keys() != new.keys() or len(old) != 4:
            raise ValueError("Perlu empat video yang sama")
        def delta(field):
            return [new[v][field] - old[v][field] for v in old]
        gains = delta("tepat")
        if (sum(gains) <= 0 or sum(n > 0 for n in gains) < 2
                or sum(delta("alarm")) > 0 or sum(delta("salah_lokasi")) > 0):
            return False
    return True


def timed_stage(system, decision):
    """Log waktu mencatat operasi. Hasil terima atau tolak diperiksa dari kotak."""
    if system == "gdino_dominan" and decision in ("lolos warna", "tolak warna"):
        return "verifikasi warna"
    if system == "gdino_v1" and decision == "langsung":
        return "utama"
    return decision


def verify_latency(system, rows, index):
    sample = benchmark.sample()
    if len(rows) != 23 or system not in SYSTEMS:
        raise ValueError(f"Latensi tidak lengkap untuk {system}")
    for i,(row,q) in enumerate(zip(rows, [sample[j] for j in (1,5,6)] + sample, strict=True)):
        qid = q["query_id"]
        expected = index[system,qid]
        calls = row["panggilan"]
        if system == "cascade":
            names = ["owl_v1"]
            if not index["owl_v1",qid]["pred_box"]:
                names.append("owl_A")
                if index["owl_A",qid]["pred_box"]:
                    names.append("gdino_v1")
        else:
            names = ["gdino_ketat" if system == "gdino_dominan" else "gdino_v1"]
        if (row["split"] != "validation" or row["model"] != system or row["query_id"] != qid
                or row["pemanasan"] != (i < 3) or row["box"] != expected["pred_box"]
                or row["jalur"] != timed_stage(system, expected["jalur"]) or [c["nama"] for c in calls] != names
                or row["forward"] != [t for c in calls for t in c["forward"]]
                or row["detektor"] != sum(c["detektor"] for c in calls)
                or not math.isfinite(row["total"]) or row["total"] < sum(c["total"] for c in calls)):
            raise ValueError(f"Profil berbeda {system} {qid}")
        for c in calls:
            ref = index[c["nama"],qid]
            if (ref["pred_box"] != c["box"] or ref["jam"] != c["jam"]
                    or len(c["forward"]) != 1 + int(c["nama"].startswith("gdino") and q["tipe"]=="relasi")
                    or any(t <= 0 for t in c["forward"])
                    or not 0 < sum(c["forward"]) <= c["detektor"] <= c["total"]):
                raise ValueError(f"Inferensi berbeda {system} {qid}")


def cascade_cost(rows):
    """Ukur tambahan per kueri terhadap panggilan OWL pertama pada kueri yang sama."""
    groups = {}
    for row in rows:
        if row["pemanasan"]:
            continue
        calls = row["panggilan"]
        total = row["total"]
        first = calls[0]["total"]
        if not math.isfinite(total) or not 0 < first <= total:
            raise ValueError("Durasi cascade tidak sah")
        groups.setdefault(len(calls), []).append((total, total - first))
    return [dict(panggilan=n, n=len(items),
                 median_total=statistics.median(t for t, _ in items),
                 median_tambahan=statistics.median(dt for _, dt in items))
            for n, items in sorted(groups.items())]


def latency(folder, records):
    index = {(r["sistem"],r["query_id"]):r for r in records if r["mode"]=="kalibrasi"}
    stats = []
    for system in SYSTEMS:
        file = folder / f"latensi_{system}.jsonl"
        rows = [json.loads(line) for line in file.read_text(encoding="utf8").splitlines()]
        verify_latency(system, rows, index)
        stats.extend(benchmark.summarize(system, rows))
        if system=="cascade":
            routes = cascade_cost(rows)
            # Panggilan pertama sama persis dengan OWLv2 v1.
            base = [dict(**r["panggilan"][0], pemanasan=r["pemanasan"]) for r in rows]
            stats.extend(benchmark.summarize("owl_v1", base))
    return stats, routes


def export(folder):
    freeze.verify()
    records = replay()
    summary = counts(records)
    for row in summary:
        if row["video_id"]=="semua":
            print(row["mode"], row["sistem"], row["tepat"], row["salah_lokasi"], row["alarm"])
    folder.mkdir(parents=True, exist_ok=True)
    write_csv(folder/"ringkasan.csv", summary)
    write_csv(folder/"per_kueri.csv", records)
    write_csv(folder/"metrik.csv", summarize(records))


def report(folder):
    freeze.verify()
    records = replay()
    summary = counts(records)
    for key, data in [("ringkasan",summary), ("per_kueri",records), ("metrik",summarize(records))]:
        serialized = [{k: "" if v is None else str(v) for k,v in row.items()} for row in data]
        if serialized != read_csv(folder/f"{key}.csv"):
            raise ValueError(f"CSV berubah {key}")
    stats, routes = latency(folder, records)
    write_csv(folder/"latensi.csv", stats)
    for stat in stats:
        if stat["tahap"] == "total":
            print(stat)
    decision = {new:assess(summary,old,new) for old,new in PAIRS}
    methods = protocol(decision)
    methods["jalur_cascade_detik"] = routes
    files = [Path(p) for p in ("ablate18.py","benchmark18.py","benchmark.py","src/extension18.py",
                               "src/ablation_metrics.py")]
    files.extend(sorted(folder.glob("*.csv")))
    files.extend(folder/f"latensi_{name}.jsonl" for name in SYSTEMS)
    methods["sha256_lf"] = {p.name:freeze.digest(p) for p in files}
    with (folder/"metode.json").open("x",encoding="utf8") as f:
        json.dump(methods,f,ensure_ascii=False,indent=2)
        f.write("\n")
    print(decision)


def protocol(decision):
    return dict(
        split="validation", sha256_kunci_v1=freeze.digest(freeze.LOCK),
        status="Eksplorasi setelah melihat validasi. Tidak ada pelatihan atau inferensi test.",
        data="20 foto dari 4 video, masing-masing 10 kueri positif dan 5 negatif per video. "
             "12 kueri negatif mengandung merah, tanpa kueri positif merah atau negatif relasi.",
        kalibrasi="Ambang hasil pilihan tahap 16 pada keempat video. Hasil optimistis karena data dipakai kembali.",
        silang_video="Gunakan ambang tahap 16 dari tiga video pada video tersisa, ulangi empat kali. "
                     "Varian dan mekanisme tetap. Ini sensitivitas pemilihan ambang, bukan uji independen "
                     "atau pengukuran ambang tetap. Filter dominasi diterapkan sesudah pemilihan ambang.",
        ambang="Kolom ambang memuat keempat ambang sumber untuk kueri itu. Aturan utama meminimalkan alarm "
               "dengan Acc@1 minimal 50%, lalu memaksimalkan deteksi tepat. Khusus owl_A, maksimalkan "
               "deteksi tepat dengan FAR maksimal 5%, lalu minimalkan alarm. Anggaran ini mengizinkan "
               "1 alarm dari 20 saat kalibrasi dan 0 dari 15 saat pemilihan di tiga video.",
        sumber="Kandidat tersimpan dibaca melalui src.validation. Keempat prediksi sumber setiap kueri dan "
               "mode dicocokkan dengan validasi_pipeline/per_kueri.csv. Foto dan kotak diperiksa terhadap v1.",
        konfigurasi={k:dict(model=m,varian=v,ketat=s,ambang_kalibrasi=t) for k,(m,v,s,t) in SETTINGS.items()},
        varian="A memakai kamus, resolver, HSV dan pemeringkatan ulang. C menambahkan CLAHE. Ambang teks GDINO "
               "0,25. Kebijakan ketat menolak relasi tanpa acuan. Kebijakan lain memakai target teratas.",
        kontrol="gdino_ketat_ambang_v1 dan gdino_fallback_ambang_ketat menyilangkan kebijakan acuan dan "
                "ambang untuk memisahkan pengaruh keduanya. gdino_v1_warna menambahkan dominasi pada v1.",
        tahap_18A="gdino_dominan menambahkan verifikasi warna setelah gdino_ketat. Untuk kata merah, oranye, "
                  "biru, warna kueri harus memiliki proporsi terbesar di antara tiga warna HSV dalam kotak "
                  "pada foto asli. Jika seri, dahulukan merah, oranye, lalu biru. Tidak ada penggantian kotak.",
        tahap_18B="cascade mempertahankan hasil owl_v1. Hanya saat abstensi, coba owl_A dan ambil kotaknya "
                  "jika gdino_v1 menjawab dengan IoU antarprediksi minimal 0,5. tanpa_konfirmasi menerima "
                  "langsung owl_A. tanpa_iou cukup mensyaratkan jawaban gdino_v1.",
        metrik="IoU minimal 0,5 terhadap target COCO untuk Acc@1. Abstensi positif bernilai nol. FAR hanya "
               "pada negatif. Arah jam dari kotak acuan mengukur galat lokasi gambar. cond_iou bersyarat "
               "deteksi benar, cond_ch bersyarat center-hit, miou_cond hanya saat menjawab positif. "
               "Interval 95% Wilson untuk proporsi, bootstrap 1.000 kali seed 42 untuk rerata IoU. "
               "Penyebut nol dikosongkan. Korelasi frame dan seleksi dapat mempersempit interval secara semu.",
        benchmark="Protokol sesi asli pada Ryzen 7 7435HS, RAM 16989736960 byte, CPU 6 thread, batch 1, lingkungan v1. "
                  "Urutan gdino_dominan, cascade, gdino_v1. Pemanasan pada indeks 1, 5, 6 (mulai 0), lalu "
                  "20 kueri benchmark.sample yang sama. OWL v1 diukur dari panggilan pertama cascade. "
                  "forward menjumlahkan waktu jaringan, detektor termasuk prosesor dan dekode. Total dari RGB "
                  "dalam memori hingga lokasi atau abstensi, tanpa muat model, UI, TTS, atau pembacaan foto. "
                  "Median dan kuartil inklusif dalam detik. Sesi pertama mengukur gdino_dominan hingga selesai. "
                  "Seri cascade yang terputus dikecualikan seluruhnya. Sesi kedua mengulang cascade dari "
                  "pemanasan dan mengukur gdino_v1. Beban latar dan perbedaan sesi dapat memengaruhi waktu.",
        jalur="Jumlah panggilan detektor per kueri. Urutannya owl_v1, owl_A, gdino_v1. Median tambahan "
              "dihitung dari selisih waktu total dan panggilan pertama per kueri. Subkelompok hanya deskriptif.",
        keputusan="Bandingkan gdino_dominan dengan gdino_v1 dan cascade dengan owl_v1. Kedua mode harus "
                  "menambah jumlah deteksi tepat secara total dan pada minimal dua video, tanpa menaikkan "
                  "total salah lokasi atau alarm di masing-masing mode. Aturan eksploratif tahap 18.",
        memenuhi_syarat=decision,
        tindak_lanjut="Tinjau kandidat sebelum penguncian baru" if any(decision.values()) else "Pertahankan v1",
        reproduksi=["python ablate18.py --output hasil_baru",
                    "python benchmark18.py --output hasil_baru --systems gdino_dominan",
                    "python benchmark18.py --output hasil_baru --systems cascade gdino_v1",
                    "python ablate18.py --report --output hasil_baru"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--report", action="store_true")
    args = parser.parse_args()
    (report if args.report else export)(args.output)
