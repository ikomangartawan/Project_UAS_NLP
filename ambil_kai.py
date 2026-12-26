"""Ambil ulasan KAI saja dari Rating_labeled.csv (IGAR v3).

Cara pakai: taruh file ini satu folder dengan Rating_labeled.csv,
lalu jalankan:  python ambil_kai.py
"""
import pandas as pd

df = pd.read_csv("Rating_labeled.csv")
print("Nama aplikasi di dataset:", df["app"].unique())

kai = df[df["app"].astype(str).str.contains(r"\bKAI\b", case=False, regex=True)]
print("Jumlah ulasan KAI:", len(kai))  # menurut publikasi dataset: 7.311

if kai.empty:
    print("Tidak ada yang cocok. Kirim daftar nama aplikasi di atas.")
else:
    kolom = ["app", "content", "score", "labelScoreBase"]
    kai[kolom].to_csv("ulasan_kai.csv", index=False, encoding="utf-8")
    print("Tersimpan: ulasan_kai.csv")
