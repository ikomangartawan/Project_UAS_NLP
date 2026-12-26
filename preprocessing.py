"""Preprocessing yang dipakai bersama oleh tahap offline dan online."""
import re
import unicodedata

SINGKATAN = {
    "gak": "tidak", "ga": "tidak", "nggak": "tidak", "ngga": "tidak", "enggak": "tidak",
    "gk": "tidak", "g": "tidak", "tdk": "tidak", "tak": "tidak",
    "gabisa": "tidak bisa", "gbs": "tidak bisa",
    "yg": "yang", "dg": "dengan", "dgn": "dengan", "udh": "sudah", "udah": "sudah",
    "sdh": "sudah", "blm": "belum", "n": "dan", "tgl": "tanggal", "bgt": "banget",
    "knp": "kenapa", "klo": "kalau", "kalo": "kalau", "jd": "jadi", "tp": "tapi",
    "bs": "bisa", "bsa": "bisa", "apk": "aplikasi", "app": "aplikasi",
}

POLA_MASKING = [
    r"\S+@\S+\.\S+",                 # email
    r"(https?://|www\.)\S+",         # URL
    r"(?<!\d)\d{16}(?!\d)",          # NIK
    r"(?<!\d)(\+62|62|0)8\d{7,12}",  # nomor telepon
    r"@\w+",                         # username
]

def masking(teks):
    for pola in POLA_MASKING:
        teks = re.sub(pola, " ", teks)
    return teks

def bersihkan(teks):
    teks = masking(str(teks))
    teks = unicodedata.normalize("NFKC", teks)
    teks = "".join(" " if unicodedata.category(c) == "Cf" else c for c in teks)
    teks = teks.lower()
    teks = re.sub(r"[^a-z0-9\s]", " ", teks)
    return " ".join(SINGKATAN.get(k, k) for k in teks.split())
