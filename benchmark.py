"""Ukur latensi CPU varian A secara terpisah per model pada validasi."""
import argparse
import csv
import hashlib
from io import BytesIO
import json
import statistics
import time
from pathlib import Path

from PIL import Image

from eval import _load_split_records, run_single_query
from src.detectors import load_owlv2, load_grounding_dino

ROOT = Path("dataset")
OUTPUT = Path("results/validasi_pipeline")
PREV = Path("results/validasi_diagnostik")
THRESHOLDS = {"owlv2": .269, "gdino": .373}


def sample():
    # Satu kueri per foto, urutan tetap untuk kedua model.
    _, _, rows = _load_split_records(ROOT, "validation")
    indices = (0, 5, 7, 9, 14, 16, 19, 23, 24, 27, 32, 33, 37, 41, 42, 45, 48, 53, 55, 59)
    chosen = [rows[i] for i in indices]
    if len(rows) != 60 or len({r["image"] for r in chosen}) != 20:
        raise ValueError("Bank kueri validasi berubah")
    return chosen


def run(model, output):
    import torch
    import transformers

    rows = sample()
    cfg = json.loads((PREV / f"{model}_config.json").read_text())
    with (PREV / "per_kueri.csv").open(encoding="utf-8-sig", newline="") as f:
        prior = {r["query_id"]: r for r in csv.DictReader(f)
                 if (r["model"], r["varian"], r["titik"], r["kebijakan"]) == (model, "A", "tetap", "fallback")}
    torch.set_num_threads(cfg["threads"])
    loader = load_owlv2 if model == "owlv2" else load_grounding_dino
    _, net, device = loader(cfg["model"])
    if (str(device), torch.__version__, transformers.__version__) != ("cpu", cfg["torch"], cfg["transformers"]):
        raise ValueError("Lingkungan berbeda dengan validasi")
    repo = "models--" + cfg["model"].replace("/", "--")
    if (Path.home() / ".cache/huggingface/hub" / repo / "refs/main").read_text().strip() != cfg["revision"]:
        raise ValueError("Revisi model berbeda")
    durations = []

    def before(module, args):
        durations.append(time.perf_counter())

    def after(module, args, result):
        durations[-1] = time.perf_counter() - durations[-1]

    start_hook = net.register_forward_pre_hook(before)
    end_hook = net.register_forward_hook(after)
    output.mkdir(parents=True, exist_ok=True)
    try:
        with (output / f"latensi_{model}.jsonl").open("x", encoding="utf8") as f:
            for i, r in enumerate(rows[:3] + rows, -2):
                path = ROOT / "validation/images" / r["image"]
                if hashlib.sha256(path.read_bytes()).hexdigest() != cfg["foto_sha256"][r["image"]]:
                    raise ValueError("Foto validasi berubah")
                with Image.open(path) as im:
                    rgb = im.convert("RGB")
                durations.clear()
                result = run_single_query(rgb, r["teks_id"], model, variant="A",
                                          th_gdino=THRESHOLDS["gdino"], th_owlv2=THRESHOLDS["owlv2"])
                pred = result["pred"]
                box = list(pred["box"]) if pred else None
                expected = prior[r["query_id"]]
                if (json.loads(expected["box"] or "null") != box or
                        (str(result["arah_jam"]) if pred else "") != expected["jam"]):
                    raise ValueError(f"Prediksi berbeda pada {r['query_id']}")
                if len(durations) != 1 + int(model == "gdino" and r["tipe"] == "relasi"):
                    raise ValueError("Jumlah forward tidak sesuai")
                rec = dict(model=model, split="validation", varian="A", kebijakan="fallback",
                           ambang=THRESHOLDS[model], pemanasan=i <= 0, query_id=r["query_id"],
                           tipe=r["tipe"], image=r["image"], forward=durations, box=box,
                           jam=result["arah_jam"], detektor=result["latency_model"], total=result["latency_total"])
                print(json.dumps(rec), file=f, flush=True)
                print(model, i, r["tipe"], round(rec["total"], 3), flush=True)
    finally:
        start_hook.remove()
        end_hook.remove()


def speak_sample(text):
    from gtts import gTTS

    buf = BytesIO()
    gTTS(text=text, lang="id").write_to_fp(buf)
    data = buf.getvalue()
    if not (data.startswith(b"ID3") or (len(data) > 1 and data[0] == 255 and data[1] >= 224)):
        raise ValueError("Data audio MP3 tidak valid")
    return len(data)


def run_tts(output):
    # Kalimat sintetis saja. Foto dan teks bank kueri tidak dikirim.
    texts = [f"Objek di arah jam {i % 12 + 1}, jarak {('dekat', 'sedang', 'jauh')[i % 3]}."
             if i % 3 != 2 else "Objek tidak ditemukan." for i in range(20)]
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    for i, text in enumerate(texts[:3] + texts):
        start = time.perf_counter()
        size = speak_sample(text)
        rows.append(dict(pemanasan=i < 3, teks=text, byte=size, tts=time.perf_counter() - start))
        print(i + 1, size, flush=True)
    with (output / "latensi_tts.jsonl").open("x", encoding="utf8") as f:
        for row in rows:
            print(json.dumps(row), file=f)


def summarize(model, rows):
    if [r["pemanasan"] for r in rows] != [True] * 3 + [False] * 20:
        raise ValueError("Perlu 3 pemanasan dan 20 pengukuran berurutan")
    stats = []
    for step in (["tts"] if model == "tts" else ["forward", "detektor", "total"]):
        values = [sum(r[step]) if step == "forward" else r[step] for r in rows[3:]]
        q1, median, q3 = statistics.quantiles(values, n=4, method="inclusive")
        stats.append(dict(model=model, tahap=step, satuan="detik", n=len(values),
                          median=median, q1=q1, q3=q3, iqr=q3-q1))
    return stats


def report(output):
    stats = []
    for name in [*THRESHOLDS, "tts"]:
        path = output / f"latensi_{name}.jsonl"
        if name == "tts" and not path.exists():
            print("Pengukuran TTS tidak tersedia")
            continue
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        if name != "tts":
            chosen = sample()
            for rec, query in zip(rows, chosen[:3] + chosen, strict=True):
                if (rec["query_id"] != query["query_id"] or rec["model"] != name
                        or not 0 < sum(rec["forward"]) <= rec["detektor"] <= rec["total"]):
                    raise ValueError("Rekaman latensi tidak sesuai")
        stats.extend(summarize(name, rows))
    with (output / "latensi.csv").open("x", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=stats[0])
        writer.writeheader()
        writer.writerows(stats)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=[*THRESHOLDS, "tts", "report"])
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    if args.model == "tts":
        run_tts(args.output)
    elif args.model == "report":
        report(args.output)
    else:
        run(args.model, args.output)
