import json

import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Prediksi Keinginan Pindah Kerja", page_icon="💼")

LABEL = {
    "akses_lamaran_linkedin": "Seberapa sering membuka lamaran kerja di LinkedIn",
    "skor_kepuasan_kerja": "Skor kepuasan kerja",
    "ukuran_perusahaan": "Jumlah karyawan di perusahaan",
    "kode_kota": "Kode kota",
    "indeks_pembangunan_kota": "Indeks pembangunan kota (0-1)",
    "persentase_kenaikan_gaji": "Persentase kenaikan gaji (%)",
    "tipe_perusahaan": "Tipe perusahaan",
    "jurusan": "Jurusan",
    "pendidikan": "Pendidikan",
    "lama_pengalaman_thn": "Lama pengalaman kerja (tahun)",
}
TIDAK_DIISI = "(tidak diisi)"


@st.cache_resource
def muat():
    model = joblib.load("model/model.joblib")
    with open("model/info.json", encoding="utf8") as f:
        return model, json.load(f)


model, info = muat()

st.title("💼 Prediksi Keinginan Pindah Kerja")
st.write("Isi data peserta pelatihan, lalu tekan **Prediksi**.")

nilai = {}
with st.form("form"):
    kolom = st.columns(2)
    for i, f in enumerate(info["fitur"]):
        with kolom[i % 2]:
            label = LABEL.get(f, f)
            if f in info["angka"]:
                a = info["angka"][f]
                nilai[f] = st.number_input(
                    label, min_value=a["min"], max_value=a["max"], value=a["median"], key=f
                )
            else:
                t = info["teks"][f]
                # "(tidak diisi)" hanya untuk kolom yang di data latih memang bisa kosong
                pilihan = t["pilihan"] + ([] if f in ("akses_lamaran_linkedin", "kode_kota") else [TIDAK_DIISI])
                nilai[f] = st.selectbox(label, pilihan, index=pilihan.index(t["modus"]), key=f)
    kirim = st.form_submit_button("Prediksi")

if kirim:
    baris = {f: (np.nan if v == TIDAK_DIISI else v) for f, v in nilai.items()}
    data = pd.DataFrame([baris])[info["fitur"]]
    peluang = model.predict_proba(data)[0, 1]
    if model.predict(data)[0] == 1:
        st.error("Hasil: peserta diperkirakan **INGIN pindah kerja**.")
    else:
        st.success("Hasil: peserta diperkirakan **TIDAK ingin pindah kerja**.")
    st.metric("Skor model untuk 'ingin pindah'", f"{peluang:.0%}")
    st.progress(float(peluang))
    st.caption("Skor ini berasal dari model yang dilatih dengan data yang diseimbangkan, "
               "jadi bukan peluang pasti.")

with st.expander("Tentang model dan fitur"):
    s = info["skor"]
    st.write(f"Model: **{info['model']}** (hasil hyperparameter tuning), memakai {len(info['fitur'])} fitur.")
    st.write(f"Di data uji: accuracy {s['Accuracy']:.2f}, precision {s['Precision']:.2f}, "
             f"recall {s['Recall']:.2f}, F1-score {s['F1-score']:.2f}.")
    st.write("Pengaruh tiap fitur (makin panjang, makin penting):")
    st.bar_chart(pd.Series({LABEL.get(k, k): v for k, v in info["penting"].items()}), horizontal=True)
