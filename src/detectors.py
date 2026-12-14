"""Wrapper inferensi zero-shot untuk Grounding DINO Tiny, OWLv2 Base-16, dan baseline YOLOv8-COCO."""
import functools

GDINO_ID = "IDEA-Research/grounding-dino-tiny"
OWLV2_ID = "google/owlv2-base-patch16-ensemble"

# Padanan nama benda Indonesia/Inggris -> nama kelas COCO-80 (untuk baseline YOLOv8-COCO).
COCO_CLASS_MAP = {
    "glass": {"cup", "wine glass"},
    "blue glass": {"cup", "wine glass"},
    "orange glass": {"cup", "wine glass"},
    "bottle": {"bottle"},
    "water bottle": {"bottle"},
    "black water bottle": {"bottle"},
    "perfume bottle": {"bottle"},
    "blue perfume bottle": {"bottle"},
    "clear perfume bottle": {"bottle"},
    "bowl": {"bowl"},
    "laptop": {"laptop"},
    "mouse": {"mouse"},
    "computer mouse": {"mouse"},
    "book": {"book"},
    "blue book": {"book"},
    "scissors": {"scissors"},
    "spoon": {"spoon"},
    "fork": {"fork"},
    "phone": {"cell phone"},
    "cell phone": {"cell phone"},
}


def _ensure_rgb(image):
    return image if image.mode == "RGB" else image.convert("RGB")


@functools.lru_cache(maxsize=1)
def load_grounding_dino(model_id=GDINO_ID):
    import torch
    from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    processor = AutoProcessor.from_pretrained(model_id)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(model_id).to(device)
    model.eval()
    return processor, model, device


@functools.lru_cache(maxsize=1)
def load_owlv2(model_id=OWLV2_ID):
    import torch
    from transformers import Owlv2ForObjectDetection, Owlv2Processor

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    processor = Owlv2Processor.from_pretrained(model_id)
    model = Owlv2ForObjectDetection.from_pretrained(model_id).to(device)
    model.eval()
    return processor, model, device


@functools.lru_cache(maxsize=1)
def load_yolov8(weights="yolov8n.pt"):
    from ultralytics import YOLO

    return YOLO(weights)


def detect_grounding_dino(image, query, threshold=0.25, text_threshold=0.25, model_id=GDINO_ID):
    """Deteksi open-set dengan Grounding DINO Tiny.

    `query` dapat berupa string tunggal (otomatis lowercase + akhiran '.')
    atau list string label (dikirim sebagai format [[label1, label2]]).
    """
    import torch

    img = _ensure_rgb(image)
    processor, model, device = load_grounding_dino(model_id)
    if isinstance(query, str):
        text_arg = query.strip().lower()
        if not text_arg.endswith("."):
            text_arg += "."
    else:
        text_arg = [[str(q).strip().lower().rstrip(".") for q in query]]

    inputs = processor(images=img, text=text_arg, return_tensors="pt").to(device)
    with torch.inference_mode():
        outputs = model(**inputs)

    res = processor.post_process_grounded_object_detection(
        outputs,
        inputs.input_ids,
        threshold=threshold,
        text_threshold=text_threshold,
        target_sizes=[(img.height, img.width)],
    )[0]

    return [
        {"box": tuple(float(v) for v in box.tolist()), "score": float(score.item()), "label": str(lbl)}
        for box, score, lbl in zip(res["boxes"], res["scores"], res["text_labels"])
    ]


def detect_owlv2(image, labels, threshold=0.10, model_id=OWLV2_ID):
    """Deteksi open-vocabulary dengan OWLv2 Base-16 (hanya satu threshold)."""
    import torch

    img = _ensure_rgb(image)
    processor, model, device = load_owlv2(model_id)
    text_labels = [[str(labels)] if isinstance(labels, str) else [str(lbl) for lbl in labels]]

    inputs = processor(text=text_labels, images=img, return_tensors="pt").to(device)
    with torch.inference_mode():
        outputs = model(**inputs)

    res = processor.post_process_grounded_object_detection(
        outputs=outputs,
        threshold=threshold,
        target_sizes=torch.tensor([(img.height, img.width)]),
        text_labels=text_labels,
    )[0]

    return [
        {"box": tuple(float(v) for v in box.tolist()), "score": float(score.item()), "label": str(lbl)}
        for box, score, lbl in zip(res["boxes"], res["scores"], res["text_labels"])
    ]


def detect_yolov8_coco(image, query_en, threshold=0.25, weights="yolov8n.pt"):
    """Baseline pembanding YOLOv8-COCO untuk kelas yang termasuk COCO-80."""
    target_classes = COCO_CLASS_MAP.get(query_en.strip().lower(), set())
    if not target_classes:
        return []

    img = _ensure_rgb(image)
    model = load_yolov8(weights)
    pred = model.predict(img, conf=threshold, verbose=False)[0]
    names = pred.names
    dets = []
    for box in pred.boxes:
        cls_name = str(names[int(box.cls.item())]).lower()
        if cls_name in target_classes:
            x0, y0, x1, y1 = (float(v) for v in box.xyxy[0].tolist())
            dets.append({"box": (x0, y0, x1, y1), "score": float(box.conf.item()), "label": cls_name})
    return dets
