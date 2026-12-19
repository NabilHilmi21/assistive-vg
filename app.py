"""Jalankan dari akar proyek dengan Python dari .venv dan requirements-ui.txt."""
from base64 import b64encode
import hashlib
import logging
from pathlib import Path

import streamlit as st

from src import assistant
from src.metrics import hitung_kecerahan

DEMO = Path("dataset/validation/images/kerja_terang_03_04.jpg")
MODELS = {"owlv2": "OWLv2", "gdino": "Grounding DINO"}
st.set_page_config(page_title="Arah Meja", layout="wide")
st.html(Path("app.css"))
load_config = st.cache_resource(show_spinner=False)(assistant.configuration)


def icon(svg):
    data = b64encode(svg.encode()).decode("ascii")
    return f'<img alt="" src="data:image/svg+xml;base64,{data}">'


def direction(hour):
    ticks = "".join(
        f'<path transform="rotate({i * 30} 50 50)" d="M50 9v5" stroke="#66958d" stroke-width="2"/>'
        for i in range(12) if i % 3
    )
    hand = "" if not hour else f"""<g transform="rotate({hour * 30} 50 50)">
        <path d="M50 50V27m-6 6 6-7 6 7" fill="none" stroke="#00695c"
         stroke-width="4" stroke-linecap="round" stroke-linejoin="round"/></g>"""
    return icon(f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100" width="88" height="88">
      <circle cx="50" cy="50" r="47" fill="white" stroke="#9ec9bf" stroke-width="2"/>
      {ticks}<g fill="#194b47" font-size="14" font-weight="700" text-anchor="middle">
      <text x="50" y="20">12</text><text x="85" y="55">3</text>
      <text x="50" y="90">6</text><text x="15" y="55">9</text></g>
      {hand}<circle cx="50" cy="50" r="5" fill="#00695c"/></svg>""")


def guidance_panel(result):
    if not result:
        title = "Cara membaca arah"
        desc = "Bayangkan jam di tengah foto. Jam 12 di atas, 3 di kanan, 6 di bawah, dan 9 di kiri."
    elif result["pred"] is None:
        title = "Benda tidak ditemukan"
        desc = "Coba nama yang lebih singkat atau ambil foto dari sudut lain."
    else:
        title = result["arah_teks"].capitalize()
        desc = f"Perkiraan jarak {result['jarak']['jarak_area']}. Kotak kuning menandai prediksi pada foto."
        if len(result["prompts"]) > 1:
            desc += " Bila benda acuan tidak terdeteksi, posisi relatif belum terkonfirmasi."
    dial = direction(result["arah_jam"] if result else None)
    st.html(f"""<section class="guide" role="status" aria-live="polite" lang="id">
        {dial}<div><h2>{title}</h2><p>{desc}</p></div></section>""")


def read_photo(source):
    if source == "Contoh":
        if not DEMO.is_file():
            st.warning("Foto contoh tidak tersedia. Pilih Unggah atau Kamera.")
            return None
        return DEMO.read_bytes()
    if source == "Unggah":
        file = st.file_uploader("Pilih foto meja", type=["jpg", "jpeg", "png", "webp"],
                                max_upload_size=15)
    else:
        file = st.camera_input("Ambil foto meja")
    return file.getvalue() if file is not None else None


def main():
    logo = icon("""<svg xmlns="http://www.w3.org/2000/svg" width="36" height="36" viewBox="0 0 36 36"
      fill="none" aria-hidden="true"><rect width="36" height="36" rx="10" fill="#00695c"/>
      <path d="M8 14V8h6m8 0h6v6m0 8v6h-6m-8 0H8v-6M18 12v6l5 3"
       stroke="white" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"/>
      <circle cx="18" cy="18" r="2.4" fill="#ffdc63"/></svg>""")
    st.html(f"""<div class="brand">{logo}Arah Meja</div>
      <h1 lang="id">Cari benda di meja</h1>""")
    left, right = st.columns([1.45, 1], gap="medium")
    image = None
    with left, st.container(key="photo"):
        source = st.segmented_control("Sumber foto", ["Contoh", "Unggah", "Kamera"],
                                      default="Contoh", required=True, width="stretch")
        data = read_photo(source)
        preview = st.empty()
        if data is not None:
            try:
                image = assistant.decode(data)
            except ValueError as exc:
                st.error(str(exc))
        if image is not None:
            name = {"Contoh": "Contoh dari data validasi", "Unggah": "Foto unggahan",
                    "Kamera": "Foto kamera"}[source]
            st.caption(f"{name} · {image.width} × {image.height} piksel")
            if hitung_kecerahan(image) < 40:
                st.warning("Foto tampak gelap. Tambah cahaya agar benda lebih mudah dikenali.")

    with right, st.container(key="search"):
        query = assistant.normalize(st.text_input("Benda yang dicari", value="gelas biru",
                                    placeholder="Misalnya, pulpen di kiri buku", max_chars=80))
        model = st.segmented_control("Model deteksi", list(MODELS), format_func=MODELS.get,
                                     default="owlv2", required=True, width="stretch")
        voice = st.toggle("Bacakan hasil", value=True)
        st.caption("Suara memakai internet. Hanya kalimat panduan yang dikirim ke Google.")
        submit = st.button("Cari benda", type="primary", width="stretch", disabled=image is None)
        if not query:
            st.warning("Masukkan nama benda yang ingin dicari.")

    state = st.session_state
    inputs = (source, hashlib.sha256(data).digest() if data else None, model, query)
    if submit or inputs != state.get("inputs") or image is None:
        state.pop("result", None)
        state.pop("audio", None)
        state.inputs = inputs

    if image is not None and source != "Kamera" and not state.get("result"):
        preview.image(image, width="stretch")
    if submit and image is not None and query:
        try:
            with st.spinner(f"{MODELS[model]} sedang mencari benda…", show_time=True):
                state.result = assistant.search(image, query, model, load_config(model))
        except (FileNotFoundError, ValueError):
            logging.exception("Pemeriksaan model atau masukan gagal")
            st.error("Periksa foto, konfigurasi, dan berkas model lokal. Jalankan dari folder proyek.")
        except Exception:
            logging.exception("Deteksi gagal")
            st.error("Pencarian gagal. Coba frasa lebih pendek atau periksa model di terminal.")

    result = state.get("result")
    if result and result["pred"] is not None:
        preview.image(assistant.mark(image, result["pred"]["box"]), width="stretch")
    elif result and source != "Kamera":
        preview.image(image, width="stretch")
    guidance_panel(result)
    if voice and result:
        if "audio" not in state:
            with st.spinner("Menyiapkan suara…"):
                state.audio = assistant.speech(assistant.guidance(result))
        if state.audio:
            st.audio(state.audio, format="audio/mp3", autoplay=submit)
        else:
            st.warning("Suara tidak tersedia. Periksa koneksi internet atau gunakan panduan teks.")
            if st.button("Coba suara lagi"):
                del state.audio
                st.rerun()
    st.caption("Aplikasi uji. Arah mengacu pada tengah foto. Jarak diperkirakan dari luas kotak deteksi dan dapat keliru.")


if __name__ == "__main__":
    main()
