"""Tahap offline. v1: python train.py | v2 (setelah umpan balik): python train.py --versi v2"""
import argparse, json, platform
import joblib, pandas as pd, sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from preprocessing import bersihkan, masking

SEED = 42
p = argparse.ArgumentParser()
p.add_argument("--versi", default="v1", choices=["v1", "v2"])
versi = p.parse_args().versi

# 1. Data dan pembersihan
df = pd.read_csv("data/raw/ulasan_kai.csv")
tahap = {"awal": len(df)}
df = df.dropna(subset=["content", "labelScoreBase"])
df = df[df.labelScoreBase.isin(["Positive", "Negative"])].copy()
tahap["setelah_hapus_kosong_dan_netral"] = len(df)
df["teks"] = df.content.map(bersihkan)
df = df[df.teks != ""]
tahap["setelah_hapus_kosong_usai_preprocessing"] = len(df)
df["label"] = (df.labelScoreBase == "Positive").astype(int)

# 2. Deduplikasi dengan label mayoritas, kelompok seri dibuang
g = df.groupby("teks").label.mean()
tahap["kelompok_konflik_label"] = int(((g > 0) & (g < 1)).sum())
tahap["kelompok_seri_dibuang"] = int((g == 0.5).sum())
data = g[g != 0.5].gt(0.5).astype(int).reset_index()
tahap["data_akhir"] = len(data)
tahap["negatif"] = int((data.label == 0).sum())
tahap["positif"] = int((data.label == 1).sum())
data.to_csv("data/data_bersih.csv", index=False)

# 3. Split 80:10:10 stratified
train, sisa = train_test_split(data, test_size=0.2, random_state=SEED, stratify=data.label)
val, test = train_test_split(sisa, test_size=0.5, random_state=SEED, stratify=sisa.label)
tahap.update(train=len(train), validation=len(val), test=len(test))

# Umpan balik hanya ditambahkan ke TRAIN
n_umpan_balik = 0
if versi == "v2":
    fb = pd.read_csv("log/umpan_balik.csv")
    fb["teks"] = fb.teks.map(bersihkan)
    fb = fb[(fb.teks != "") & ~fb.teks.isin(pd.concat([val.teks, test.teks]))]
    fb = fb.drop_duplicates("teks", keep="last")
    n_umpan_balik = len(fb)
    if n_umpan_balik == 0:
        raise SystemExit("Tidak ada koreksi yang bisa dipakai.")
    train = pd.concat([train[~train.teks.isin(fb.teks)], fb[["teks", "label_benar"]].rename(columns={"label_benar": "label"})])

# 4. Latih dan pilih konfigurasi lewat validation
kandidat = [("Naive Bayes", {"alpha": a}) for a in (0.1, 0.5, 1.0)]
kandidat += [("Logistic Regression", {"C": c}) for c in (0.1, 1.0, 10.0)]
hasil = []
for ngram in [(1, 1), (1, 2)]:
    vec = TfidfVectorizer(max_features=10000, ngram_range=ngram)
    Xtr, Xva = vec.fit_transform(train.teks), vec.transform(val.teks)
    for nama, par in kandidat:
        m = MultinomialNB(**par) if nama == "Naive Bayes" else LogisticRegression(
            **par, class_weight="balanced", max_iter=2000, random_state=SEED)
        m.fit(Xtr, train.label)
        f1 = f1_score(val.label, m.predict(Xva), average="macro")
        hasil.append(dict(model=nama, ngram=ngram, parameter=par, f1_val=f1, obj=m, vec=vec))

# 5. Uji konfigurasi terbaik tiap pendekatan pada test
ringkas = []
for nama in ("Naive Bayes", "Logistic Regression"):
    b = max((h for h in hasil if h["model"] == nama), key=lambda h: h["f1_val"])
    pred = b["obj"].predict(b["vec"].transform(test.teks))
    ringkas.append(dict(model=nama, ngram=str(b["ngram"]), parameter=str(b["parameter"]),
                        macro_f1_validation=round(b["f1_val"], 4),
                        macro_f1_test=round(f1_score(test.label, pred, average="macro"), 4)))
terbaik = max(hasil, key=lambda h: h["f1_val"])
model, vec = terbaik["obj"], terbaik["vec"]
pred = model.predict(vec.transform(test.teks))
cm = confusion_matrix(test.label, pred)

# 6. Simpan artefak
joblib.dump(model, f"models/model_{versi}.joblib")
joblib.dump(vec, f"models/tfidf_{versi}.joblib")
json.dump({"0": "Negatif", "1": "Positif"}, open("models/label_map.json", "w"))
json.dump(dict(versi=versi, seed=SEED, model=terbaik["model"], parameter=terbaik["parameter"],
               ngram=terbaik["ngram"], max_features=10000, fitur=len(vec.vocabulary_),
               umpan_balik_dipakai=n_umpan_balik, python=platform.python_version(),
               scikit_learn=sklearn.__version__), open(f"models/config_{versi}.json", "w"), indent=2)
pd.DataFrame(ringkas).to_csv(f"hasil/hasil_evaluasi_{versi}.csv", index=False)
pd.DataFrame(cm, index=["aktual_negatif", "aktual_positif"],
             columns=["pred_negatif", "pred_positif"]).to_csv(f"hasil/confusion_matrix_{versi}.csv")
json.dump(tahap, open("hasil/tahapan_data.json", "w"), indent=2)

# Kesalahan pada validation, urut dari yang paling yakin
prob = model.predict_proba(vec.transform(val.teks))
salah = val.assign(prediksi=prob.argmax(1), keyakinan=prob.max(1))
salah = salah[salah.label != salah.prediksi].sort_values("keyakinan", ascending=False)
salah.to_csv(f"hasil/kesalahan_validation_{versi}.csv", index=False)

print(json.dumps(tahap, indent=2))
print(pd.DataFrame(ringkas).to_string(index=False))
print("Model terpilih:", terbaik["model"], terbaik["parameter"], terbaik["ngram"])
print(cm)
print(classification_report(test.label, pred, digits=4))
