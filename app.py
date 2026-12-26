"""Tahap online. Jalankan: streamlit run app.py"""
import csv, json, time
from datetime import datetime
from pathlib import Path
import joblib, pandas as pd, streamlit as st
from preprocessing import bersihkan, masking

DASAR = Path(__file__).parent
LOG, UMPAN = DASAR / "log/log_demo.csv", DASAR / "log/umpan_balik.csv"
VERSI = "v2" if (DASAR / "models/model_v2.joblib").exists() else "v1"

@st.cache_resource
def muat(versi):
    return (joblib.load(DASAR / f"models/model_{versi}.joblib"),
            joblib.load(DASAR / f"models/tfidf_{versi}.joblib"),
            json.loads((DASAR / "models/label_map.json").read_text()))

def catat(path, baris):
    path.parent.mkdir(exist_ok=True)
    baru = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=baris.keys())
        if baru:
            w.writeheader()
        w.writerow(baris)

model, vec, label = muat(VERSI)
st.title("Analisis Sentimen Ulasan Aplikasi KAI")
st.caption(f"Model {VERSI}. Jangan menulis data pribadi.")
teks = st.text_area("Tulis ulasan", max_chars=2000)

if st.button("Analisis"):
    st.session_state.pop("hasil", None)
    mulai = time.perf_counter()
    bersih = bersihkan(teks)
    if not teks.strip():
        st.warning("Input masih kosong.")
    elif not any(c.isalpha() for c in bersih):
        st.warning("Ulasan harus berisi kata, bukan hanya angka, simbol, atau emoji.")
    else:
        X = vec.transform([bersih])
        if X.nnz == 0:
            st.warning("Tidak ada kata yang dikenali model. Coba tulis ulasan berbahasa Indonesia.")
        else:
            prob = model.predict_proba(X)[0]
            kelas = int(prob.argmax())
            ms = (time.perf_counter() - mulai) * 1000
            h = dict(waktu=datetime.now().isoformat(timespec="seconds"), teks=masking(teks),
                     prediksi=label[str(kelas)], probabilitas=round(float(prob[kelas]), 4),
                     waktu_respons_ms=round(ms, 3), versi=VERSI)
            catat(LOG, h)
            st.session_state.hasil = h

h = st.session_state.get("hasil")
if h:
    (st.success if h["prediksi"] == "Positif" else st.error)(f"Sentimen: {h['prediksi']}")
    st.write(f"Keyakinan: {h['probabilitas']:.1%} | Waktu respons: {h['waktu_respons_ms']} ms")
    if h["probabilitas"] < 0.6:
        st.warning("Keyakinan rendah, periksa secara manual.")
    benar = st.radio("Label yang benar menurut Anda", ["Negatif", "Positif"],
                     index=["Negatif", "Positif"].index(h["prediksi"]))
    if st.button("Kirim umpan balik"):
        catat(UMPAN, dict(waktu=h["waktu"], teks=h["teks"], prediksi=h["prediksi"],
                          label_benar=int(benar == "Positif"), versi=VERSI))
        st.info("Umpan balik tersimpan.")

if LOG.exists():
    ms = pd.read_csv(LOG).waktu_respons_ms
    st.divider()
    st.write(f"{len(ms)} percobaan | rata-rata {ms.mean():.2f} ms | maksimum {ms.max():.2f} ms")
