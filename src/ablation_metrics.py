"""Ringkasan ablasi tahap 18C dengan definisi metrik yang sama seperti saat kalibrasi."""
from calibrate import grouped
from src.metrics import evaluasi_rekaman


def summarize(records):
    """Pisahkan hasil per sistem dan mode. Nilai None menandai penyebut nol."""
    runs = {}
    for row in records:
        if row["split"] != "validation":
            raise ValueError("Ablasi hanya untuk validasi")
        if (row["tipe"] == "negatif") != (row["gt_box"] is None):
            raise ValueError(f"Kotak acuan tidak sesuai dengan tipe kueri {row['query_id']}")
        queries = runs.setdefault((row["sistem"], row["mode"]), {})
        if row["query_id"] in queries:
            raise ValueError(f"Kueri duplikat dalam sistem dan mode yang sama {row['query_id']}")
        queries[row["query_id"]] = row

    names = [k for k in evaluasi_rekaman([]) if k not in ("n_pos", "n_neg")]
    output = []
    for (system, mode), queries in runs.items():
        info = dict(sistem=system, mode=mode, split="validation")
        # grouped melewatkan metrik tanpa penyebut. Pertahankan baris kosong
        # agar tabel antarvarian tetap dapat disandingkan.
        groups = {}
        for row in grouped(list(queries.values()), info):
            groups.setdefault(row["kelompok"], {})[row["metrik"]] = row
        for group, metrics in groups.items():
            for name in names:
                if name in metrics:
                    output.append(metrics[name])
                else:
                    output.append(dict(info, kelompok=group, metrik=name, n=0, jumlah=None,
                                       nilai=None, metode="bootstrap" if name.startswith("miou") else "Wilson",
                                       bawah_95=None, atas_95=None))
    return output
