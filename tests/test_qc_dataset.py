"""Unit test untuk scripts/qc_dataset.py. Jalankan: python -m unittest discover -s tests -v"""
import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import qc_dataset as qc  # noqa: E402


def tulis_jpg(path, w=640, h=360, val=120):
    path.parent.mkdir(parents=True, exist_ok=True)
    img = np.full((h, w, 3), val, np.uint8)
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    path.write_bytes(buf.tobytes())


def tulis_metadata(root, rows):
    cols = ["image", "video_id", "split", "lokasi", "pencahayaan", "kepadatan", "kecerahan", "catatan"]
    with open(root / "metadata.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(cols)
        w.writerows(rows)


def tulis_coco(path, images, categories, annotations):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({
        "images": images,
        "categories": categories,
        "annotations": annotations,
    }), encoding="utf-8")


def tulis_queries(path, rows):
    cols = ["query_id", "image", "split", "tipe", "teks_id", "teks_en_gold", "annotation_id", "bbox_gt", "catatan"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(cols)
        w.writerows(rows)


class QcDatasetTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name) / "dataset"
        self.root.mkdir()

    def tearDown(self):
        self._tmp.cleanup()

    def test_dataset_sehat_lolos_tanpa_error(self):
        rows = []
        for split, vid, cahaya, val in [
            ("validation", "kerja_terang_03", "terang", 110),
            ("test", "kerja_redup_01", "redup", 35),
        ]:
            for i in range(1, 5):
                fname = f"{vid}_{i:02d}.jpg"
                tulis_jpg(self.root / split / "images" / fname, val=val)
                rows.append([fname, vid, split, "kerja", cahaya, "sedang", str(float(val)), ""])
        tulis_metadata(self.root, rows)

        hasil = qc.periksa_dataset(self.root)
        self.assertEqual(hasil["errors"], [])
        self.assertEqual(hasil["counts"][("validation", "terang")], 4)
        self.assertEqual(hasil["counts"][("test", "redup")], 4)

    def test_mendeteksi_kebocoran_video_lintas_split_dan_portrait(self):
        tulis_jpg(self.root / "validation" / "images" / "kerja_terang_01_01.jpg", w=360, h=640, val=100)
        tulis_jpg(self.root / "test" / "images" / "kerja_terang_01_02.jpg", w=640, h=360, val=100)
        tulis_metadata(self.root, [
            ["kerja_terang_01_01.jpg", "kerja_terang_01", "validation", "kerja", "terang", "sedang", "100.0", ""],
            ["kerja_terang_01_02.jpg", "kerja_terang_01", "test", "kerja", "terang", "sedang", "100.0", ""],
        ])

        hasil = qc.periksa_dataset(self.root)
        pesan = "\n".join(hasil["errors"])
        self.assertIn("lintas split", pesan.lower())
        self.assertIn("portrait", pesan.lower())

    def test_mendeteksi_tumpang_tindih_kecerahan_terang_dan_redup(self):
        tulis_jpg(self.root / "validation" / "images" / "kerja_terang_03_01.jpg", val=60)
        tulis_jpg(self.root / "test" / "images" / "kerja_redup_01_01.jpg", val=80)
        tulis_metadata(self.root, [
            ["kerja_terang_03_01.jpg", "kerja_terang_03", "validation", "kerja", "terang", "sedang", "60.0", ""],
            ["kerja_redup_01_01.jpg", "kerja_redup_01", "test", "kerja", "redup", "sedang", "80.0", ""],
        ])

        hasil = qc.periksa_dataset(self.root)
        self.assertTrue(any("tumpang tindih" in w.lower() for w in hasil["warnings"]))

    def test_validasi_coco_dan_queries_menangkap_negatif_bocor_dan_atribut_tanpa_distractor(self):
        img_name = "kerja_terang_03_01.jpg"
        tulis_jpg(self.root / "validation" / "images" / img_name, w=640, h=360, val=100)
        tulis_metadata(self.root, [
            [img_name, "kerja_terang_03", "validation", "kerja", "terang", "sedang", "100.0", ""],
        ])
        tulis_coco(
            self.root / "validation" / "annotations_val.json",
            images=[{"id": 1, "file_name": img_name, "width": 640, "height": 360}],
            categories=[
                {"id": 1, "name": "gelas_biru"},
                {"id": 2, "name": "gunting"},
            ],
            annotations=[
                {"id": 10, "image_id": 1, "category_id": 1, "bbox": [50, 50, 80, 100]},
                {"id": 11, "image_id": 1, "category_id": 2, "bbox": [200, 50, 70, 40]},
            ],
        )
        tulis_queries(self.root / "queries.csv", [
            ["Q001", img_name, "validation", "atribut", "gelas biru", "blue cup", "10", "50,50,80,100", ""],
            ["N001", img_name, "validation", "negatif", "gunting", "scissors", "", "", ""],
        ])

        hasil = qc.periksa_dataset(self.root)
        err_text = "\n".join(hasil["errors"]).lower()
        warn_text = "\n".join(hasil["warnings"]).lower()
        self.assertIn("gunting", err_text)
        self.assertIn("distractor", warn_text)

    def test_validasi_coco_menangkap_dimensi_tidak_cocok(self):
        img_name = "kerja_terang_03_01.jpg"
        tulis_jpg(self.root / "validation" / "images" / img_name, w=1280, h=720, val=100)
        tulis_metadata(self.root, [
            [img_name, "kerja_terang_03", "validation", "kerja", "terang", "sedang", "100.0", ""],
        ])
        tulis_coco(
            self.root / "validation" / "annotations_val.json",
            images=[{"id": 1, "file_name": img_name, "width": 640, "height": 640}],
            categories=[{"id": 1, "name": "dompet"}],
            annotations=[{"id": 10, "image_id": 1, "category_id": 1, "bbox": [10, 10, 50, 50]}],
        )
        hasil = qc.periksa_dataset(self.root)
        self.assertTrue(any("ukuran" in e.lower() for e in hasil["errors"]))

    def test_hanya_satu_kategori_cahaya_tidak_meninggalkan_list_kosong_dan_bbox_gt_dicek(self):
        img_name = "kerja_terang_01_01.jpg"
        tulis_jpg(self.root / "test" / "images" / img_name, w=640, h=360, val=100)
        tulis_metadata(self.root, [
            [img_name, "kerja_terang_01", "test", "kerja", "terang", "renggang", "100.0", ""],
        ])
        tulis_coco(
            self.root / "test" / "annotations_test.json",
            images=[{"id": 1, "file_name": img_name, "width": 640, "height": 360}],
            categories=[{"id": 1, "name": "mouse"}],
            annotations=[{"id": 5, "image_id": 1, "category_id": 1, "bbox": [10, 20, 30, 40]}],
        )
        tulis_queries(self.root / "queries.csv", [
            ["Q001", img_name, "test", "nama_benda", "mouse", "mouse", "5", "99,99,10,10", ""],
        ])
        hasil = qc.periksa_dataset(self.root)
        self.assertEqual(list(hasil["cahaya"].keys()), ["terang"])
        self.assertTrue(any("bbox_gt" in e.lower() for e in hasil["errors"]))

    def test_menangkap_negatif_multi_kata_dan_atribut_warna_sama_dan_bom(self):
        img_name = "kerja_terang_03_01.jpg"
        tulis_jpg(self.root / "validation" / "images" / img_name, w=640, h=360, val=100)
        tulis_metadata(self.root, [
            [img_name, "kerja_terang_03", "validation", "kerja", "terang", "sedang", "100.0", ""],
        ])
        tulis_coco(
            self.root / "validation" / "annotations_val.json",
            images=[{"id": 1, "file_name": f"images/{img_name}", "width": 640, "height": 360}],
            categories=[
                {"id": 1, "name": "gelas_biru"},
                {"id": 2, "name": "botol_minum_hitam"},
            ],
            annotations=[
                {"id": 10, "image_id": 1, "category_id": 1, "bbox": [10, 10, 50, 50]},
                {"id": 11, "image_id": 1, "category_id": 1, "bbox": [100, 10, 50, 50]},
                {"id": 12, "image_id": 1, "category_id": 2, "bbox": [200, 10, 50, 90]},
            ],
        )
        cols = ["query_id", "image", "split", "tipe", "teks_id", "teks_en_gold", "annotation_id", "bbox_gt", "catatan"]
        with open(self.root / "queries.csv", "w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            w.writerow(cols)
            w.writerows([
                ["Q001", img_name, "validation", "atribut", "gelas biru", "blue cup", "10.0", "10,10,50,50", ""],
                ["N001", img_name, "validation", "negatif", "botol minum", "water bottle", "", "", ""],
                ["N002", img_name, "validation", "negatif", "gelas merah", "red cup", "", "", "hard negative"],
            ])
        hasil = qc.periksa_dataset(self.root)
        err_text = "\n".join(hasil["errors"]).lower()
        warn_text = "\n".join(hasil["warnings"]).lower()
        self.assertIn("botol minum", err_text)
        self.assertNotIn("gelas merah", err_text)
        self.assertIn("atribut berbeda", warn_text)

    def test_menangkap_coco_korup_dan_gambar_tidak_teranotasi_dan_tipe_salah(self):
        img1 = "kerja_terang_03_01.jpg"
        img2 = "kerja_terang_03_02.jpg"
        tulis_jpg(self.root / "validation" / "images" / img1, w=640, h=360, val=100)
        tulis_jpg(self.root / "validation" / "images" / img2, w=640, h=360, val=100)
        tulis_metadata(self.root, [
            [img1, "kerja_terang_03", "validation", "kerja", "terang", "sedang", "100.0", ""],
            [img2, "kerja_terang_03", "validation", "kerja", "terang", "sedang", "100.0", ""],
        ])
        tulis_coco(
            self.root / "validation" / "annotations_val.json",
            images=[{"id": 1, "file_name": img1, "width": 640, "height": 360}],
            categories=[{"id": 1, "name": "dompet"}],
            annotations=[{"id": 1, "image_id": 1, "category_id": 1, "bbox": [10, 10, 40, 40]}],
        )
        tulis_queries(self.root / "queries.csv", [
            ["Q001", img1, "validation", "typo_tipe", "dompet", "wallet", "1", "10,10,40,40", ""],
            ["N001", img1, "validation", "negatif", "piring", "plate", "", "1,2,3,4", ""],
        ])
        hasil = qc.periksa_dataset(self.root)
        err_text = "\n".join(hasil["errors"]).lower()
        self.assertIn(img2, err_text)
        self.assertIn("typo_tipe", err_text)
        self.assertIn("bbox_gt", err_text)

    def test_csv_rusak_dan_coco_json_korup_dilaporkan_tanpa_crash(self):
        img1 = "kerja_terang_03_01.jpg"
        tulis_jpg(self.root / "validation" / "images" / img1, w=640, h=360, val=100)
        (self.root / "metadata.csv").write_text("image,video_id,split\nfoo.jpg,v1,validation\n", encoding="utf-8")
        (self.root / "validation" / "annotations_val.json").write_text("{corrupt", encoding="utf-8")
        hasil = qc.periksa_dataset(self.root)
        self.assertTrue(len(hasil["errors"]) >= 2)


if __name__ == "__main__":
    unittest.main()
