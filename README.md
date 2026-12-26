# Analisis Sentimen Biner (Positif/Negatif) Ulasan Aplikasi KAI Berbahasa Indonesia dengan TF-IDF

I Komang Artawan (2313231002),

Lanjutan UTS NLP. Model mengklasifikasikan ulasan berbahasa Indonesia menjadi Positif atau Negatif (TF-IDF + Logistic Regression).

**Laporan UAS** mata kuliah Pemrosesan Bahasa Alami (MKP04). Dosen: I Made Anom Mahartha Dinata, S.Kom., M.Kom.

## Tujuan dan kelanjutan UTS
Membantu pengelola atau pengembang aplikasi KAI memilah keluhan. Input: teks ulasan. Output: Positif atau Negatif beserta keyakinan dan waktu respons.

UTS menyiapkan data enam aplikasi (617.722 ulasan) sampai TF-IDF. UAS berfokus pada KAI, lalu menambahkan pelatihan, evaluasi, aplikasi, log, dan umpan balik.

## Pipeline
- **Offline:** data ulasan KAI → pembersihan dan deduplikasi → split 80:10:10 → TF-IDF (fit pada train) → latih, validasi, uji → simpan ke `models/`
- **Online:** input → validasi → preprocessing yang sama → TF-IDF transform → prediksi → tampilan → log dan umpan balik

## Data
| Tahap | Jumlah |
| --- | --- |
| Ulasan KAI awal | 7.311 |
| Setelah hapus teks kosong dan label netral | 6.521 |
| Setelah hapus teks kosong usai preprocessing | 6.507 |
| Setelah deduplikasi (35 kelompok konflik, 9 seri dibuang) | 5.285 |
| Negatif / positif | 3.072 / 2.213 |
| Train / validation / test | 4.228 / 528 / 529 |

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
    cd Project_UAS_NLP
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

## Hasil evaluasi (model v1, n-gram 1-2)
| Model | Macro-F1 validation | Macro-F1 test |
| --- | --- | --- |
| Naive Bayes (alpha 0,1), baseline | 0,8365 | 0,8128 |
| Logistic Regression (C=1), dipilih | 0,8653 | 0,8621 |

| Confusion matrix test | Prediksi negatif | Prediksi positif |
| --- | --- | --- |
| Aktual negatif | 272 | 35 |
| Aktual positif | 36 | 186 |

## Validasi input dan waktu respons
Aplikasi menolak input kosong, input tanpa kata (hanya angka, simbol, atau emoji), dan teks tanpa kata yang dikenali model. Panjang dibatasi 2.000 karakter. Keyakinan di bawah 60% diberi peringatan.

Dari 17 percobaan di laptop penulis: rata-rata 7,60 ms, maksimum 35,19 ms. Prediksi pertama pada uji dari folder baru: 193,69 ms.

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
- Bantuan AI: Claude (Anthropic) membantu menulis kode, menjalankan pelatihan awal, menyusun dokumentasi dan draf laporan, serta mencari referensi.
