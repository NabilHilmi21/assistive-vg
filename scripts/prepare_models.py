"""Siapkan bobot yang sesuai dengan konfigurasi uji akhir."""
import argparse
import json

import freeze
from src.assistant import LOCK_V1, configuration


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", nargs="?", choices=["owlv2", "gdino", "all"], default="all")
    args = parser.parse_args()
    if freeze.digest(freeze.LOCK) != LOCK_V1:
        parser.error("Konfigurasi berbeda dari versi uji akhir.")
    models = json.loads(freeze.LOCK.read_bytes())["model"]
    names = list(models) if args.model == "all" else [args.model]

    # Selesaikan unduhan sebelum pemeriksaan lingkungan mengaktifkan mode luring.
    for name in names:
        model = models[name]
        folder = freeze.snapshot(model)
        files = list(model["sha256_snapshot"])
        if not all((folder / f).is_file() for f in files):
            from huggingface_hub import snapshot_download

            print("Mengunduh", model["id"])
            snapshot_download(model["id"], revision=model["revision"],
                              cache_dir=folder.parents[2], allow_patterns=files)
    for name in names:
        configuration(name)
        print(name, "siap")


if __name__ == "__main__":
    main()
