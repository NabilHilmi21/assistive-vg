"""Benchmark CPU validasi tahap 18. Satu proses, satu kueri per foto setelah tiga pemanasan."""
import argparse
import json
import time
from pathlib import Path

from PIL import Image

import benchmark
import freeze
from eval import run_single_query
from src.detectors import load_grounding_dino, load_owlv2
from src.extension18 import cascade, dominant

OUTPUT = Path("results/validasi_18")
SETTINGS = {
    "owl_v1": ("owlv2", "C", False, .347),
    "owl_A": ("owlv2", "A", False, .237),
    "gdino_v1": ("gdino", "C", False, .543),
    "gdino_ketat": ("gdino", "C", True, .354),
}
SYSTEMS = ("gdino_dominan", "cascade", "gdino_v1")


def measure(system, rgb, text, paths, durations):
    calls = []

    def detect(key):
        model, variant, strict, t = SETTINGS[key]
        start = time.perf_counter()
        durations.clear()
        out = run_single_query(rgb, text, model, variant=variant, strict=strict,
                               th_gdino=t, th_owlv2=t, snapshot_path=paths[model])
        elapsed = time.perf_counter() - start
        pred = out["pred"]
        calls.append(dict(nama=key, forward=durations.copy(), total=elapsed,
                          detektor=out["latency_model"], box=pred["box"] if pred else None,
                          jam=out["arah_jam"]))
        return pred

    start = time.perf_counter()
    if system == "cascade":
        pred, route, _ = cascade(detect)
    elif system == "gdino_dominan":
        pred, shares = dominant(rgb, text, detect("gdino_ketat"))
        route = "verifikasi warna" if shares else "tanpa verifikasi warna"
    elif system == "gdino_v1":
        pred, route = detect(system), "utama"
    else:
        raise ValueError(system)
    return dict(total=time.perf_counter()-start, jalur=route, box=pred["box"] if pred else None,
                forward=[v for c in calls for v in c["forward"]],
                detektor=sum(c["detektor"] for c in calls), panggilan=calls)


def run(output, systems):
    cfg = freeze.verify()
    paths = {m: str(freeze.snapshot(w)) for m,w in cfg["model"].items()}
    sample = benchmark.sample()
    if any(r["split"] != "validation" for r in sample):
        raise ValueError("Hanya validasi")
    output.mkdir(parents=True, exist_ok=True)
    durations, hooks = [], []

    def before(module, args):
        durations.append(time.perf_counter())

    def after(module, args, result):
        durations[-1] = time.perf_counter() - durations[-1]

    try:
        for model, load in [("gdino", load_grounding_dino), ("owlv2", load_owlv2)]:
            _, net, device = load(paths[model])
            if str(device) != "cpu":
                raise ValueError("Perlu CPU")
            hooks.extend([net.register_forward_pre_hook(before), net.register_forward_hook(after)])
        for system in systems:
            with (output / f"latensi_{system}.jsonl").open("x", encoding="utf8") as f:
                # Ketiga kueri pemanasan memanggil kedua model pada cascade.
                for i, row in enumerate([sample[j] for j in (1,5,6)] + sample, -2):
                    with Image.open(benchmark.ROOT / "validation/images" / row["image"]) as im:
                        rgb = im.convert("RGB")
                    rec = measure(system, rgb, row["teks_id"], paths, durations)
                    rec.update(model=system, split="validation", pemanasan=i<=0, query_id=row["query_id"])
                    print(json.dumps(rec, allow_nan=False), file=f, flush=True)
                    print(system, i, rec["jalur"], round(rec["total"], 3), flush=True)
    finally:
        for hook in hooks:
            hook.remove()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--systems", nargs="+", choices=SYSTEMS, default=SYSTEMS)
    args = parser.parse_args()
    run(args.output, args.systems)
