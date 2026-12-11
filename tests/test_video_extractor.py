"""Jalankan dari root repo: python -m unittest discover -s tests -v"""
import csv
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import video_extractor as ve  # noqa: E402


def buat_video(path, w=320, h=180, detik=12, fps=10, bergerak=True):
    """Video sintetis: kotak putih di latar hitam, bergeser (bergerak) atau diam."""
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    assert vw.isOpened(), "VideoWriter mp4v tidak tersedia"
    for i in range(detik * fps):
        f = np.zeros((h, w, 3), np.uint8)
        x = int(i / (detik * fps) * (w - 60)) if bergerak else 100
        cv2.rectangle(f, (x, 60), (x + 60, 120), (255, 255, 255), -1)
        vw.write(f)
    vw.release()


class VideoExtractorTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self._tmp.name)
        self.root = self.dir / "dataset"

    def tearDown(self):
        self._tmp.cleanup()

    def video(self, nama, **kw):
        p = self.dir / f"{nama}.mp4"
        buat_video(p, **kw)
        return p

    def ekstrak(self, nama="kerja_terang_01", split="test", **kw):
        return ve.ekstrak(self.video(nama), split=split, kepadatan="sedang",
                          root=self.root, interval=1.0, trim=1.0, **kw)

    def test_video_bergerak_menghasilkan_max_frames_dan_nama_benar(self):
        simpan = self.ekstrak(max_frames=5)
        self.assertEqual(len(simpan), 5)
        self.assertEqual([p.name for p in simpan],
                         [f"kerja_terang_01_{i:02d}.jpg" for i in range(1, 6)])
        self.assertTrue(all(p.parent == self.root / "test" / "images" for p in simpan))

    def test_metadata_ditulis_per_gambar_dengan_kolom_lengkap(self):
        self.ekstrak(max_frames=5)
        with open(self.root / "metadata.csv", newline="", encoding="utf-8") as f:
            baris = list(csv.DictReader(f))
        self.assertEqual(len(baris), 5)
        self.assertEqual(list(baris[0].keys()), ve.KOLOM)
        self.assertEqual(baris[0]["video_id"], "kerja_terang_01")
        self.assertEqual((baris[0]["lokasi"], baris[0]["pencahayaan"]), ("kerja", "terang"))
        self.assertEqual((baris[0]["split"], baris[0]["kepadatan"]), ("test", "sedang"))
        self.assertGreater(float(baris[0]["kecerahan"]), 0)

    def test_video_diam_hanya_menyimpan_satu_frame_karena_duplikat(self):
        p = self.video("makan_redup_01", bergerak=False)
        simpan = ve.ekstrak(p, split="test", kepadatan="renggang", root=self.root,
                            interval=1.0, trim=1.0, max_frames=5)
        self.assertEqual(len(simpan), 1)

    def test_video_id_yang_sudah_dipakai_ditolak_dan_tidak_menimpa(self):
        pertama = self.ekstrak()
        isi = pertama[0].read_bytes()
        with self.assertRaises(SystemExit):
            self.ekstrak()
        self.assertEqual(pertama[0].read_bytes(), isi)

    def test_video_id_yang_sama_di_split_lain_ditolak_agar_tidak_bocor(self):
        self.ekstrak(split="test")
        with self.assertRaises(SystemExit):
            self.ekstrak(split="validation")
        self.assertFalse((self.root / "validation" / "images").exists()
                         and any((self.root / "validation" / "images").iterdir()))

    def test_video_id_dengan_format_salah_ditolak(self):
        p = self.video("gambar_mouse2")
        with self.assertRaises(SystemExit):
            ve.ekstrak(p, split="test", kepadatan="sedang", root=self.root)

    def test_split_atau_kepadatan_tidak_valid_ditolak(self):
        p = self.video("nakas_terang_01")
        with self.assertRaises(SystemExit):
            ve.ekstrak(p, split="train", kepadatan="sedang", root=self.root)
        with self.assertRaises(SystemExit):
            ve.ekstrak(p, split="test", kepadatan="ramai", root=self.root)

    def test_video_portrait_ditolak(self):
        p = self.video("kerja_terang_02", w=180, h=320)
        with self.assertRaises(SystemExit):
            ve.ekstrak(p, split="test", kepadatan="sedang", root=self.root)

    def test_foto_dikecilkan_ke_max_side_tanpa_mengubah_orientasi(self):
        p = self.video("kerja_terang_03", w=640, h=360)
        simpan = ve.ekstrak(p, split="test", kepadatan="sedang", root=self.root,
                            interval=1.0, trim=1.0, max_side=320)
        h, w = cv2.imread(str(simpan[0])).shape[:2]
        self.assertEqual((w, h), (320, 180))

    def test_gagal_menulis_di_tengah_tidak_meninggalkan_file_atau_baris_dan_bisa_diulang(self):
        asli, n = cv2.imencode, {"i": 0}

        def sering_gagal(*a, **k):
            n["i"] += 1
            return (False, None) if n["i"] == 3 else asli(*a, **k)

        with mock.patch.object(ve.cv2, "imencode", side_effect=sering_gagal):
            with self.assertRaises(SystemExit):
                self.ekstrak(max_frames=5)
        imgs = self.root / "test" / "images"
        self.assertEqual(list(imgs.glob("*.jpg")) if imgs.exists() else [], [])
        meta = self.root / "metadata.csv"
        self.assertFalse(meta.exists() and "kerja_terang_01" in meta.read_text(encoding="utf-8"))
        self.assertEqual(len(self.ekstrak(max_frames=5)), 5)  # ulang tidak ditolak

    def test_root_dengan_karakter_non_ascii_tetap_menulis_foto(self):
        self.root = self.dir / "é_ü" / "ds"
        simpan = self.ekstrak(max_frames=5)
        self.assertEqual(len(simpan), 5)
        self.assertTrue(all(p.stat().st_size > 0 for p in simpan))

    def test_metadata_csv_kosong_tidak_merusak_run_berikutnya(self):
        self.root.mkdir(parents=True)
        (self.root / "metadata.csv").write_bytes(b"")
        self.ekstrak("kerja_terang_01")
        self.ekstrak("kerja_terang_02")  # sebelumnya KeyError 'video_id'
        with open(self.root / "metadata.csv", newline="", encoding="utf-8") as f:
            self.assertEqual(next(csv.reader(f)), ve.KOLOM)

    def test_parameter_tidak_masuk_akal_ditolak(self):
        p = self.video("kerja_terang_04")
        for kw in ({"max_frames": 0}, {"max_frames": -1}, {"interval": 0}, {"trim": -1}):
            with self.assertRaises(SystemExit, msg=str(kw)):
                ve.ekstrak(p, split="test", kepadatan="sedang", root=self.root, **kw)
        self.assertFalse((self.root / "metadata.csv").exists())

    def test_video_lebih_pendek_dari_dua_kali_trim_ditolak(self):
        p = self.video("kerja_terang_05", detik=2)
        with self.assertRaises(SystemExit):
            ve.ekstrak(p, split="test", kepadatan="sedang", root=self.root, interval=1.0, trim=1.0)

    def test_file_video_tidak_ada_ditolak(self):
        with self.assertRaises(SystemExit):
            ve.ekstrak(self.dir / "kerja_terang_09.mp4", split="test",
                       kepadatan="sedang", root=self.root)

    def test_dup_negatif_ditolak(self):
        p = self.video("kerja_redup_01")
        with self.assertRaises(SystemExit):
            ve.ekstrak(p, split="test", kepadatan="sedang", root=self.root, dup=-1.0)

    def test_cli_menerima_opsi_dup_untuk_video_redup(self):
        p = self.video("kerja_redup_02")
        argv_lama = sys.argv
        try:
            sys.argv = [
                "video_extractor.py", str(p),
                "--split", "validation", "--kepadatan", "sedang",
                "--root", str(self.root), "--interval", "1.0", "--trim", "1.0", "--dup", "0.0",
            ]
            with self.assertRaises(SystemExit) as ctx:
                import runpy
                runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts" / "video_extractor.py"),
                               run_name="__main__")
            self.assertEqual(ctx.exception.code, 0)
        finally:
            sys.argv = argv_lama
        self.assertEqual(len(list((self.root / "validation" / "images").glob("kerja_redup_02_*.jpg"))), 5)

    def test_rotasi_negatif_90_tanpa_auto_rotate_dideteksi_sebagai_portrait(self):
        p = self.video("kerja_terang_06", w=320, h=180)
        orig_cap = ve.cv2.VideoCapture

        class FakeCap:
            def __init__(self, *a, **k):
                self._cap = orig_cap(*a, **k)
            def isOpened(self): return self._cap.isOpened()
            def set(self, prop, val): return False
            def get(self, prop):
                if prop == ve.cv2.CAP_PROP_ORIENTATION_AUTO:
                    return 0.0
                if prop == ve.cv2.CAP_PROP_ORIENTATION_META:
                    return -90.0
                return self._cap.get(prop)
            def grab(self): return self._cap.grab()
            def retrieve(self): return self._cap.retrieve()
            def release(self): return self._cap.release()

        with mock.patch.object(ve.cv2, "VideoCapture", side_effect=FakeCap):
            with self.assertRaises(SystemExit):
                ve.ekstrak(p, split="test", kepadatan="sedang", root=self.root, interval=1.0, trim=1.0)

    def test_video_persegi_dan_parameter_nan_ditolak(self):
        p_sq = self.video("kerja_terang_07", w=320, h=320)
        with self.assertRaises(SystemExit):
            ve.ekstrak(p_sq, split="test", kepadatan="sedang", root=self.root, interval=1.0, trim=1.0)
        p_ok = self.video("kerja_terang_08", w=320, h=180)
        for kw in ({"interval": float("nan")}, {"trim": float("inf")}, {"dup": float("nan")}):
            with self.assertRaises(SystemExit, msg=str(kw)):
                ve.ekstrak(p_ok, split="test", kepadatan="sedang", root=self.root, **kw)

    def test_rotasi_90_pada_buffer_portrait_tanpa_auto_rotate_diputar_jadi_landscape(self):
        p = self.video("kerja_terang_10", w=180, h=320)
        orig_cap = ve.cv2.VideoCapture

        class FakeCap:
            def __init__(self, *a, **k): self._cap = orig_cap(*a, **k)
            def isOpened(self): return self._cap.isOpened()
            def set(self, prop, val): return False
            def get(self, prop):
                if prop == ve.cv2.CAP_PROP_ORIENTATION_AUTO: return 0.0
                if prop == ve.cv2.CAP_PROP_ORIENTATION_META: return 90.0
                return self._cap.get(prop)
            def grab(self): return self._cap.grab()
            def retrieve(self): return self._cap.retrieve()
            def release(self): return self._cap.release()

        with mock.patch.object(ve.cv2, "VideoCapture", side_effect=FakeCap):
            simpan = ve.ekstrak(p, split="test", kepadatan="sedang", root=self.root, interval=1.0, trim=1.0)
        h, w = cv2.imread(str(simpan[0])).shape[:2]
        self.assertGreater(w, h)

    def test_gagal_tulis_metadata_membersihkan_foto_agar_bisa_diulang(self):
        p = self.video("kerja_terang_11")
        meta = self.root / "metadata.csv"
        self.root.mkdir(parents=True, exist_ok=True)
        meta.write_text("kolom_salah\n", encoding="utf-8")
        with self.assertRaises(SystemExit):
            ve.ekstrak(p, split="test", kepadatan="sedang", root=self.root, interval=1.0, trim=1.0)
        imgs = self.root / "test" / "images"
        self.assertEqual(list(imgs.glob("*.jpg")) if imgs.exists() else [], [])


if __name__ == "__main__":
    unittest.main()
