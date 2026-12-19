"""Pilih dari validasi dan periksa kunci. python freeze.py --create hanya untuk pembekuan awal."""
import argparse
import hashlib
import json
import os
import platform
from importlib.metadata import version
from pathlib import Path

from calibrate import cuts, runs
from src.detectors import GDINO_ID, OWLV2_ID
from src.validation import PRIOR, ROOT, START, read_csv

SOURCE = Path("results/validasi_pipeline")
LOCK = Path("results/konfigurasi_final.json")
MODEL_IDS = {"gdino": GDINO_ID, "owlv2": OWLV2_ID}


def select(rows=None):
    """Ulangi aturan utama 16E pada seluruh kurva. Pecahkan seri antarvarian pada tahap 17."""
    curves = {(m, v, p): {} for m in START for v in "ABCD" for p in ("fallback", "ketat")}
    for r in read_csv(SOURCE / "sweep.csv") if rows is None else rows:
        key = r["model"], r["varian"], r["kebijakan"]
        t = round(float(r["ambang"]) * 1000)
        h, a = int(r["tepat"]), int(r["alarm"])
        if (r["split"] != "validation" or key not in curves or t in curves[key]
                or t / 1000 != float(r["ambang"]) or not 0 <= h <= 40 or not 0 <= a <= 20
                or float(r["acc1"]) != h / 40 or float(r["far"]) != a / 20):
            raise ValueError(f"Titik kurva tidak sah {key} {t}")
        curves[key][t] = h, a

    candidates = {m: [] for m in START}
    for (m, v, p), curve in curves.items():
        if curve.keys() != set(range(START[m], 1001)):
            raise ValueError(f"Grid tidak lengkap {m} {v} {p}")
        t, feasible = cuts(curve, 40, 20)["utama"]
        if feasible:
            hits, alarms = curve[t]
            span = next(pair for pair in runs(k for k in curve if curve[k] == curve[t])
                        if pair[0] <= t / 1000 <= pair[1])
            candidates[m].append(dict(varian=v, kebijakan=p, ambang=t / 1000,
                                      tepat=hits, alarm=alarms, rentang=span))

    result = {}
    for m, options in candidates.items():
        if not options:
            raise ValueError(f"Tidak ada konfigurasi layak untuk {m}")
        best = min((r["alarm"], -r["tepat"]) for r in options)
        ties = [r for r in options if (r["alarm"], -r["tepat"]) == best]
        def width(r):
            lo, hi = r["rentang"]
            return round((hi - lo) * 1000)
        winner = max(ties, key=width)
        if sum(width(r) == width(winner) for r in ties) != 1:
            raise ValueError("Seri belum terpecahkan")
        result[m] = dict(winner, seri=ties)
    return result


def digest(path, *, binary=False):
    if binary:
        with path.open("rb") as f:
            return hashlib.file_digest(f, "sha256").hexdigest()
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def snapshot(model):
    hub = Path(os.environ.get("HF_HUB_CACHE", Path.home() / ".cache/huggingface/hub"))
    folder = "models--" + model["id"].replace("/", "--")
    return (hub / folder / "snapshots" / model["revision"]).resolve()


def environment():
    for key, value in {"HF_HUB_OFFLINE": "1", "OMP_NUM_THREADS": "6", "MKL_NUM_THREADS": "6"}.items():
        os.environ[key] = value
    import torch
    if torch.cuda.is_available() or torch.get_num_threads() != 6 or torch.__version__ != "2.13.0+cpu":
        raise ValueError("Perlu lingkungan CPU dan 6 thread seperti validasi")
    deps = "filelock torchvision transformers huggingface-hub tokenizers safetensors numpy pillow opencv-python"
    return dict(python=platform.python_version(), torch=str(torch.__version__), device="cpu",
                thread=6, batch=1, offline=True, paket={p: version(p) for p in deps.split()})


def manifest():
    if Path.cwd().resolve() != Path(__file__).resolve().parent:
        raise ValueError("Jalankan dari direktori utama proyek")
    winners = select()
    env = environment()
    method = json.loads((SOURCE / "metode.json").read_text(encoding="utf-8"))
    # eval.py kini memuat pengaman test. Modul pemrosesan tetap sama dengan tahap 16.
    modules = [Path(p) for p in method["sha256_kode"] if p.startswith("src/") or p == "calibrate.py"]
    for path in modules:
        if digest(path) != method["sha256_kode"][path.as_posix()]:
            raise ValueError(f"Kode berbeda dari validasi {path}")
    val_images = {p.name: digest(p, binary=True) for p in (ROOT / "validation/images").glob("*.jpg")}
    for m, w in winners.items():
        cfg = json.loads((PRIOR / f"{m}_config.json").read_text(encoding="utf-8"))
        if (cfg["model"] != MODEL_IDS[m] or cfg["split"] != "validation"
                or cfg["transformers"] != env["paket"]["transformers"]
                or cfg["torch"] != env["torch"] or cfg["threads"] != env["thread"]
                or cfg["device"] != env["device"] or cfg["batch"] != env["batch"]
                or cfg["foto_sha256"] != val_images):
            raise ValueError(f"Revisi validasi tidak cocok untuk {m}")
        w.update(id=cfg["model"], revision=cfg["revision"])
        folder = snapshot(w)
        files = {p.relative_to(folder).as_posix(): digest(p, binary=True)
                 for p in sorted(folder.rglob("*")) if p.is_file()}
        if "model.safetensors" not in files or len(files) != 8:
            raise ValueError(f"Snapshot tidak lengkap {folder}")
        w["sha256_snapshot"] = files

    files = [Path(p) for p in ("eval.py", "freeze.py", "src/__init__.py", "requirements.txt",
                               "dataset/queries.csv", "dataset/metadata.csv",
                               "dataset/test/annotations_test.json", "dataset/validation/annotations_val.json")]
    files.extend(modules)
    files.extend(PRIOR / f"{m}_config.json" for m in START)
    files.extend(SOURCE / name for name in ("metode.json", "pilihan.csv", "sweep.csv", "per_kueri.csv",
                                            "metrik.csv", "silang_video.csv"))
    hashes = {p.as_posix(): digest(p) for p in sorted(files)}
    meta = read_csv(ROOT / "metadata.csv")
    queries = read_csv(ROOT / "queries.csv")
    seen = set()
    for split, n, videos, pos in [("validation", 20, 4, 40), ("test", 50, 10, 200)]:
        images = sorted((ROOT / split / "images").glob("*.jpg"))
        group = [r for r in meta if r["split"] == split]
        scenes = {r["video_id"] for r in group}
        rows = [q for q in queries if q["split"] == split]
        names = {p.name for p in images}
        if (len(images) != n or len(group) != n or {r["image"] for r in group} != names
                or len(scenes) != videos or seen & scenes or len(rows) != pos + n
                or {r["image"] for r in rows} != names
                or {r["image"] for r in rows if r["tipe"] == "negatif"} != names
                or sum(r["tipe"] == "negatif" for r in rows) != n):
            raise ValueError(f"Pembagian data berubah {split}")
        seen.update(scenes)
        hashes.update({p.as_posix(): digest(p, binary=True) for p in images})
    return dict(
        seleksi="Hanya validation, 40 positif dan 20 negatif dari empat video. Test hanya diperiksa integritas berkasnya.",
        utama="Acc@1 minimal 50%, alarm paling sedikit, lalu deteksi tepat terbanyak. Median bawah ambang seri per konfigurasi.",
        seri="Tahap 17, setelah melihat validasi. Pilih rentang kontinu terlebar di sekitar ambang seri pada grid 0,001. Aturan FAR maksimal 5% hanya eksplorasi.",
        batasan="Rentang ini mengukur sensitivitas terhadap ambang pada validasi. Hasil dapat berubah pada video lain.",
        model=winners, lingkungan=env,
        pipeline=dict(translator_mode="kamus", use_resolver=True, legacy_heads=False, text_th_gdino=.25,
                      filter_kecerahan=False, skor=">", iou_min=.5, dead_zone=.1,
                      C="CLAHE Lab L 2,0 grid 8x8, HSV pada RGB asli dan pemeringkatan ulang tanpa templat",
                      fallback="Pilih target teratas jika acuan tidak lolos"),
        uji=dict(split="test", positif=200, negatif=50, foto=50, video=10),
        sha256_teks_lf_foto_biner=hashes)


def create():
    if LOCK.exists():
        raise FileExistsError(LOCK)
    data = manifest()
    with LOCK.open("x", encoding="utf-8", newline="\n") as f:
        json.dump(data, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write("\n")


def verify():
    expected = json.loads(LOCK.read_text(encoding="utf-8"))
    actual = manifest()
    if actual != expected:
        changed = [k for k in actual.keys() | expected.keys() if actual.get(k) != expected.get(k)]
        raise ValueError(f"Kunci berbeda, evaluasi dibatalkan {changed}")
    return actual


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--create", action="store_true")
    if parser.parse_args().create:
        create()
    for name, config in verify()["model"].items():
        print(name, config["varian"], config["kebijakan"], config["ambang"])
    print("Kunci sesuai", digest(LOCK))
