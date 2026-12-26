"""Uji 15 input lewat app.py. Jalankan: python uji_input.py"""
from pathlib import Path
import pandas as pd
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).parent / "app.py")
INPUT = [
    "aplikasinya sangat membantu untuk memesan tiket",
    "mudah dipakai dan cepat",
    "terima kasih kai sangat puas",
    "pesan tiket jadi lebih praktis",
    "tampilan baru bagus sekali",
    "tidak bisa login setelah update",
    "sering keluar sendiri saat dibuka",
    "gagal terus saat bayar tiket",
    "kode verifikasi tidak pernah masuk",
    "aplikasinya lemot banget",
    "bagus tapi sering eror",
    "tidak buruk juga aplikasinya",
    "mantap sekali sampai tidak bisa dipakai",
    "",
]
at = AppTest.from_file(APP, default_timeout=60).run()
for i, teks in enumerate(INPUT, 1):
    at.text_area[0].input(teks)
    at.button[0].click().run()
    hasil = [e.value for e in at.success] + [e.value for e in at.error] + [e.value for e in at.warning]
    print(i, repr(teks), "->", " | ".join(hasil))

ms = pd.read_csv(Path(__file__).parent / "log/log_demo.csv").waktu_respons_ms
print(f"\nSeluruh log: {len(ms)} percobaan, rata-rata {ms.mean():.2f} ms, maksimum {ms.max():.2f} ms")