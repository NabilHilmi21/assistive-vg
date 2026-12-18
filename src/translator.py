"""Penerjemah kueri Bahasa Indonesia -> Inggris: kamus frasa baseline & OPUS-MT."""
import functools
import re

# Frasa terurut panjang-ke-pendek agar frasa majemuk tidak rusak oleh kata tunggal.
FRASA_BENDA = [
    ("botol obat tutup merah", ("medicine bottle with red cap", "bottle")),
    ("botol parfum bening", ("clear perfume bottle", "bottle")),
    ("botol parfum biru", ("blue perfume bottle", "bottle")),
    ("botol parfum", ("perfume bottle", "bottle")),
    ("botol minum hitam", ("black water bottle", "bottle")),
    ("botol minum", ("water bottle", "bottle")),
    ("kacamata hitam", ("black sunglasses", "glasses")),
    ("kacamata bening", ("clear eyeglasses", "glasses")),
    ("kacamata baca", ("eyeglasses", "glasses")),
    ("charger putih", ("white charger", "charger")),
    ("kotak tisu", ("tissue box", "box")),
    ("sticky notes", ("sticky notes", "notes")),
    ("catatan tempel", ("sticky notes", "notes")),
    ("jam tangan", ("wristwatch", "watch")),
    ("gelas biru", ("blue glass", "glass")),
    ("gelas oranye", ("orange glass", "glass")),
    ("pulpen biru", ("blue pen", "pen")),
    ("pulpen hitam", ("black pen", "pen")),
    ("buku biru", ("blue book", "book")),
    ("gelas", ("glass", "glass")),
    ("pulpen", ("pen", "pen")),
    ("pena", ("pen", "pen")),
    ("kacamata", ("glasses", "glasses")),
    ("botol", ("bottle", "bottle")),
    ("charger", ("charger", "charger")),
    ("pengisi daya", ("charger", "charger")),
    ("tisu", ("tissue box", "box")),
    ("buku", ("book", "book")),
    ("piring", ("plate", "plate")),
    ("mangkok", ("bowl", "bowl")),
    ("mangkuk", ("bowl", "bowl")),
    ("laptop", ("laptop", "laptop")),
    ("mouse", ("computer mouse", "mouse")),
    ("tetikus", ("computer mouse", "mouse")),
    ("dompet", ("wallet", "wallet")),
    ("kunci", ("keys", "keys")),
    ("gunting", ("scissors", "scissors")),
    ("termometer", ("thermometer", "thermometer")),
    ("sendok", ("spoon", "spoon")),
    ("garpu", ("fork", "fork")),
    ("topi", ("hat", "hat")),
    ("ponsel", ("cell phone", "phone")),
    ("hp", ("cell phone", "phone")),
    ("meja", ("table", "table")),
]

WARNA_ATRIBUT = {
    "biru": "blue",
    "oranye": "orange",
    "hitam": "black",
    "putih": "white",
    "bening": "clear",
    "transparan": "clear",
    "merah": "red",
    "kuning": "yellow",
    "hijau": "green",
    "cokelat": "brown",
    "coklat": "brown",
    "abu": "gray",
    "abu-abu": "gray",
    "gelap": "dark",
    "kecil": "small",
    "besar": "large",
}

RELASI_PATTERNS = [
    ("di sebelah kiri dari", "left", "to the left of"),
    ("di sebelah kiri", "left", "to the left of"),
    ("sebelah kiri", "left", "to the left of"),
    ("di kiri", "left", "to the left of"),
    ("kiri", "left", "to the left of"),
    ("di sebelah kanan dari", "right", "to the right of"),
    ("di sebelah kanan", "right", "to the right of"),
    ("sebelah kanan", "right", "to the right of"),
    ("di kanan", "right", "to the right of"),
    ("kanan", "right", "to the right of"),
    ("di atasnya", "on_top", "on top of"),
    ("di atas", "on_top", "on top of"),
    ("di bawah", "below", "below"),
    ("di dekat", "near", "near"),
    ("dekat", "near", "near"),
    ("di samping", "near", "next to"),
    ("samping", "near", "next to"),
]


def _terjemahkan_frasa_benda(frasa_id):
    """Terjemahkan 1 frasa benda + atribut ID -> (english, head_noun)."""
    s = " ".join(frasa_id.strip().lower().replace("_", " ").split())
    if not s:
        raise ValueError("Kueri tidak boleh kosong")

    for pat, (en, head) in FRASA_BENDA:
        if s == pat:
            return en, head

    tokens = s.split()
    matched_noun, head = None, tokens[-1]
    remaining = list(tokens)
    for pat, (en, pat_head) in FRASA_BENDA:
        pat_tokens = pat.split()
        if len(remaining) >= len(pat_tokens) and remaining[: len(pat_tokens)] == pat_tokens:
            matched_noun, head = en, pat_head
            remaining = remaining[len(pat_tokens) :]
            break

    if matched_noun is None:
        return s, head

    attrs = [WARNA_ATRIBUT.get(t, t) for t in remaining]
    return f"{' '.join(attrs)} {matched_noun}".strip(), head


def parse_kueri_kamus(teks_id, *, include_ref_head=False):
    """Terjemahkan kueri ID. Sertakan ref_head_noun bila diminta agar format lama tetap valid."""
    s = " ".join(teks_id.strip().lower().replace("_", " ").split())
    if not s:
        raise ValueError("Kueri tidak boleh kosong")

    for pat_id, rel_key, rel_en in RELASI_PATTERNS:
        m = re.match(rf"^(.+?)\s+{re.escape(pat_id)}\s+(.+?)$", s)
        if m:
            target_en, head_noun = _terjemahkan_frasa_benda(m.group(1))
            ref_en, ref_head = _terjemahkan_frasa_benda(m.group(2))
            return {
                "full_en": f"{target_en} {rel_en} {ref_en}",
                "target_en": target_en,
                "head_noun": head_noun,
                "relasi": rel_key,
                "ref_en": ref_en,
                **({"ref_head_noun": ref_head} if include_ref_head else {}),
            }

    target_en, head_noun = _terjemahkan_frasa_benda(s)
    return {
        "full_en": target_en,
        "target_en": target_en,
        "head_noun": head_noun,
        "relasi": None,
        "ref_en": None,
        **({"ref_head_noun": None} if include_ref_head else {}),
    }


def gold_head(teks_en):
    """Kata utama dari pola Inggris bank validasi, tanpa mengakses kueri Indonesia."""
    target = re.split(r"\s+to the (?:left|right) of\s+", teks_en.strip().lower(), maxsplit=1)[0]
    if not target:
        raise ValueError("Teks Inggris acuan kosong")
    noun = target.split()[-1]
    return {"wristwatch": "watch", "eyeglasses": "glasses", "sunglasses": "glasses"}.get(noun, noun)


def terjemahkan_kamus(teks_id):
    """Kembalikan terjemahan Bahasa Inggris memakai kamus frasa/pola."""
    return parse_kueri_kamus(teks_id)["full_en"]


@functools.lru_cache(maxsize=1)
def _load_opus_mt(model_name="Helsinki-NLP/opus-mt-id-en"):
    import torch
    from transformers import MarianMTModel, MarianTokenizer

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = MarianTokenizer.from_pretrained(model_name)
    model = MarianMTModel.from_pretrained(model_name).to(device)
    model.eval()
    return tokenizer, model, device


def terjemahkan_opus_mt(teks_id, model_name="Helsinki-NLP/opus-mt-id-en"):
    """Terjemahkan kueri ID->EN memakai Helsinki-NLP/opus-mt-id-en (offline CPU/GPU)."""
    s = " ".join(teks_id.strip().split())
    if not s:
        raise ValueError("Kueri tidak boleh kosong")
    import torch

    tokenizer, model, device = _load_opus_mt(model_name)
    inputs = tokenizer([s], return_tensors="pt", padding=True, truncation=True).to(device)
    with torch.inference_mode():
        generated = model.generate(**inputs, max_new_tokens=48)
    return tokenizer.batch_decode(generated, skip_special_tokens=True)[0].strip()
