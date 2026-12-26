# Analisis Sentimen Biner (Positif/Negatif) Ulasan Aplikasi KAI Berbahasa Indonesia dengan TF-IDF

I Komang Artawan (2313231002),

Lanjutan UTS NLP. Model mengklasifikasikan ulasan berbahasa Indonesia menjadi Positif atau Negatif (TF-IDF + Logistic Regression).

## Fungsi berkas
| Berkas | Fungsi |
| --- | --- |
| ambil_kai.py | Mengambil ulasan KAI dari Rating_labeled.csv |
| preprocessing.py | Pembersihan teks, dipakai offline dan online |
| train.py | Offline: pelatihan, evaluasi, penyimpanan model |
| app.py | Online: aplikasi Streamlit |
| requirements.txt | Pustaka dan versinya |
| models/model_v1.joblib, model_v2.joblib | Model terlatih |
| models/tfidf_v1.joblib, tfidf_v2.joblib | Vectorizer yang di-fit pada train |
| models/label_map.json | 0 = Negatif, 1 = Positif |
| models/config_v1.json, config_v2.json | Parameter, seed, versi pustaka |
| data/data_bersih.csv | Teks setelah preprocessing |
| hasil/ | Skor, confusion matrix, tahapan data, daftar kesalahan |
| log/log_demo.csv | Teks (dimasking), prediksi, waktu respons |
| log/umpan_balik.csv | Koreksi pengguna |

## Instalasi (Python 3.11 atau lebih baru, Windows)
    git clone https://github.com/ikomangartawan/Project_UAS_NLP.git
    cd <folder-repositori>
    python -m venv .venv
    .venv\Scripts\activate
    python -m pip install -r requirements.txt

## Memuat model
Model ikut terunduh saat clone, di folder models/. Tidak perlu melatih ulang.

```python
import joblib
from preprocessing import bersihkan

model = joblib.load("models/model_v2.joblib")
tfidf = joblib.load("models/tfidf_v2.joblib")
x = tfidf.transform([bersihkan("tidak bisa login setelah update")])
print(model.predict(x)[0])  # 0 = Negatif, 1 = Positif
```

## Menjalankan aplikasi
    python -m streamlit run app.py

Aplikasi terbuka di http://localhost:8501 dan memakai model v2 jika berkasnya ada.

## Contoh input dan output (model v2)
| Input | Output |
| --- | --- |
| aplikasinya sangat membantu untuk memesan tiket | Positif (93,5%) |
| tidak bisa login setelah update | Negatif (96,7%) |
| bagus tapi sering eror | Positif (57,7%) |
| (kosong) | Peringatan: Input masih kosong. |

## Melatih ulang
1. Unduh Rating_labeled.csv dari IGAR v3, lalu jalankan `python ambil_kai.py` di folder yang sama.
2. Pindahkan ulasan_kai.csv ke data/raw/.
3. Jalankan `python train.py` (v1), lalu `python train.py --versi v2` (memakai log/umpan_balik.csv).

## Versi model
| Versi | Perubahan | Macro-F1 validation | Macro-F1 test |
| --- | --- | --- | --- |
| v1 | Model awal | 0,8653 | 0,8621 |
| v2 (dipakai pada demo) | Umpan balik ditambahkan ke data train saja | 0,8633 | 0,8621 |

Kasus koreksi "bagus tapi sering eror" (seharusnya Negatif): keyakinan Positif turun dari 63,3% ke 57,7%, tetapi prediksi belum berubah.

## Keterbatasan
Label berasal dari rating, hanya dua kelas, hanya ulasan KAI, dan lemah pada ulasan campuran, sindiran, serta salah ketik.

## Sumber dan lisensi
- Data: M. Isnan dan B. Pardamean, "IGAR: Indonesian Government App Review Dataset", Mendeley Data, V3, doi:10.17632/7zryc6k76z.3, CC BY 4.0. Data difilter (KAI), dimasking, dan dibersihkan.
- Model: dilatih sendiri dari data di atas, dibagikan dengan atribusi yang sama (CC BY 4.0).
- Pustaka: scikit-learn (BSD-3-Clause), pandas (BSD-3-Clause), joblib (BSD-3-Clause), Streamlit (Apache 2.0).
- Bantuan AI: Claude (Anthropic) membantu menulis kode, menjalankan pelatihan awal, dan menyusun dokumentasi.
