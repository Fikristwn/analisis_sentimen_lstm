from flask import Flask, render_template, request
import pandas as pd
import re
import pickle
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory

app = Flask(__name__)

# ===================== LOAD MODEL =====================
model = load_model("model_sentimen_lstm.h5")
with open("tokenizer.pkl", "rb") as f:
    tokenizer = pickle.load(f)
MAX_LEN = 100  # pastikan sama seperti saat training

# ===================== LOAD NORMALISASI =====================
norm_df = pd.read_csv("lexicon.csv")
if 'slang' in norm_df.columns and 'formal' in norm_df.columns:
    normalisasi = dict(zip(norm_df['slang'], norm_df['formal']))
else:
    print("Kolom lexicon.csv tidak sesuai. Gunakan 'slang' & 'formal'")
    normalisasi = {}

# ===================== STOPWORDS =====================
with open("stopwords.txt") as f:
    stopwords = set(f.read().splitlines())

# ===================== NEGASI =====================
negasi = {"tidak", "bukan", "belum"}
stopwords = stopwords - negasi  # jangan hapus negasi

# ===================== STEMMER =====================
factory = StemmerFactory()
stemmer = factory.create_stemmer()

# ===================== LEXICON =====================
NEGATIVE_STRONG = [
    "jelek", "buruk", "kecewa", "parah", "tidak", "salah",
    "menyebalkan", "tolak", "menolak", "tidak setuju",
    "kurang setuju", "gak setuju", "nggak setuju", "benci",
    "gagal", "zalim", "salah kaprah"
]

POSITIVE_STRONG = [
    "bagus", "baik", "mantap", "puas", "hebat", "luar biasa", "dukung",
    "setuju", "oke", "bagus sekali", "top"
]

# lexicon kata/frasa -> skor
lexicon = {
    "positif": {
        "bagus":1,"baik":1,"puas":1,"mantap":1,"senang":1,"setuju":1,"mendukung":1,
        "efektif":1,"solusi":1,"berhasil":1,"memuaskan":1,"positif":1,"cakap":1,
        "lancar":1,"produktif":1,"terpercaya":1,"progresif":1,"innovatif":1,"adil":1,
        "transparan":1,"membantu":1,"solutif":1,"cerdas":1,"pintar":1,"terampil":1,
        "kompeten":1,"terhormat":1,"konsisten":1,"strategis":1,"optimal":1,"efisien":1,
        "maju":1,"sukses":1,"kreatif":1,"bermanfaat":1,"berdaya":1,"bersih":1,
        "positifnya":1,"keren":1,"luar_biasa":1,"menyenangkan":1,"menguntungkan":1,
        "gemilang":2,"unggul":2,"cemerlang":2,"berprestasi":2,"produktifnya":1,
        "terpuji":2,"berkualitas":2,"terjamin":2,"solutifnya":2,"proaktif":2,"responsif":2,
        "berdaya_guna":2,"unggulan":2,"hebat":2,"efisiennya":1,"produktif_kerja":1
    },
    "negatif": {
        "buruk":1,"jelek":1,"gagal":2,"tidak":1,"rusak":1,"malapetaka":3,"kecewa":2,
        "menyedihkan":2,"problem":1,"corrupt":3,"tidaksehat":2,"macet":1,"terlambat":1,
        "merugikan":2,"cacat":2,"krisis":3,"negatif":1,"bermasalah":2,"meresahkan":2,
        "takut":1,"panik":1,"khawatir":1,"menekan":2,"kacau":2,"ganggu":2,
        "bencana":3,"keluhan":2,"tragedi":3,"kriminal":3,"sulit":2,"bahaya":3,
        "korupsi":3,"gagal_total":3,"tidak_efektif":2,"tidak_adil":2,"kacau_balau":2,
        "tidak_transparan":2,"sengketa":2,"konflik":2,"curang":3,"sanksi":2,"hukuman":2,
        "kriminalitas":3,"kehilangan":2,"penipuan":3,"pemogokan":2,"protes":2,
        "kemarahan":2,"ketidakpuasan":3,"kekacauan":2,"kemunduran":2,"keterlambatan":2,
        "kerusuhan":2,"penyalahgunaan":3,"kemerosotan":2,"krisis_ekonomi":3,
        "ketegangan":2,"ketidakpercayaan":3,"kesulitan":2,"kemiskinan":2,"kerugian":3,
        "kecewa_besar":3,"kebingungan":2,"ketidakadilan":3,"gangguan":2,
        "ancaman":2,"tenggat":2,"perselisihan":2,"ketegangan_sosial":3,"maladministrasi":3,
        "ketidakpastian":2,"kebocoran":2,"pelanggaran":3,"pelanggaran_hukum":3,
        "penyalahgunaan_wewenang":3,"diskriminasi":3,"monopoli":2,"ketidakprofesionalan":2,
        "penundaan":2,"kemunduran_proyek":2,"kekurangan":2,"kegagalan_sistem":3,
        "kekacauan_organisasi":3,"pemadaman":2,"kekerasan":3,"penyusutan":2,
        "penyebaran_salah":2,"gangguan_sistem":2,"ketidakstabilan":3,
        "pelanggaran_regulasi":3,"penolakan":2,"kelalaian":2,"ketidakmampuan":2,"pengurangan":2,
        "korupsi_besar":3,"proyek_gagal":3,"tidak_menguntungkan":2,"birokrasi":2,
        "penyalahgunaan_wenang":3,"kerugian_besar":3,"kegagalan_proyek":3,
        "ketidakadilan_sistem":3,"ketidakprofesionalan_pegawai":2,
        "maladministrasi_proses":2,"pengurangan_anggaran":2,"keterlambatan_proyek":2,
        "kebijakan_gagal":3,"kecurangan":3,"birokrasi_rumit":2,"ketidakefisienan":2,
        "pelanggaran_prosedur":3,"pemotongan_anggaran":2,"pengurangan_fasilitas":2,
        "penundaan_kegiatan":2
    }
}

# Gabungkan lexicon positif & negatif untuk scoring
merged_lexicon = {**lexicon['positif'], **lexicon['negatif']}

# ===================== PREPROCESSING =====================
def preprocess_text(text):
    text = text.lower()
    text = re.sub(r"http\S+|www\S+|@\S+", "", text)
    text = re.sub(r"[^a-z\s]", "", text)
    words = text.split()

    # normalisasi slang
    words = [normalisasi.get(w, w) for w in words]

    # hapus stopwords (kecuali negasi)
    words = [w for w in words if w not in stopwords]

    # stemming
    words = [stemmer.stem(w) for w in words]

    return " ".join(words)

# ===================== LEXICON SCORING DENGAN NEGASI & FRASA =====================
def lexicon_score(text):
    score = 0
    words = text.split()
    i = 0
    while i < len(words):
        # cek bigram/frasa 2 kata
        if i < len(words) - 1:
            bigram = f"{words[i]}_{words[i+1]}"
            if bigram in merged_lexicon:
                s = merged_lexicon[bigram]
                if i > 0 and words[i-1] in negasi:
                    s = -s
                score += s
                i += 2
                continue
        # cek kata tunggal
        s = merged_lexicon.get(words[i], 0)
        if i > 0 and words[i-1] in negasi:
            s = -s
        score += s
        i += 1
    return score

# ===================== HYBRID PREDICTION =====================
def hybrid_predict(text):
    clean = preprocess_text(text)
    tokens = clean.split()

    # 1️⃣ Kalimat sangat pendek → lexicon
    if len(tokens) <= 2:
        label_score = lexicon_score(clean)
        if label_score > 0:
            return clean, "Positif", round(label_score, 2)
        elif label_score < 0:
            return clean, "Negatif", round(abs(label_score), 2)
        else:
            return clean, "Netral", 0

    # 2️⃣ Kata kuat override
    for w in tokens:
        if w in NEGATIVE_STRONG:
            return clean, "Negatif", 1.0
        if w in POSITIVE_STRONG:
            return clean, "Positif", 1.0

    # 3️⃣ Prediksi LSTM
    seq = tokenizer.texts_to_sequences([clean])
    pad = pad_sequences(seq, maxlen=MAX_LEN)
    probs = model.predict(pad, verbose=0)[0]
    label_idx = np.argmax(probs)
    label_map = {0: "Negatif", 1: "Netral", 2: "Positif"}

    # lexicon score
    lex_score = lexicon_score(clean)
    if lex_score >= 1.5:
        final_label = "Positif"
        final_score = probs[2]
    elif lex_score <= -1.5:
        final_label = "Negatif"
        final_score = probs[0]
    else:
        final_label = label_map[label_idx]
        final_score = probs[label_idx]

    return clean, final_label, round(float(final_score), 4)

# ===================== ROUTE =====================
@app.route("/", methods=["GET", "POST"])
def index():
    teks_asli = ""
    teks_preproses = ""
    hasil = ""
    skor = 0
    tabel = None

    if request.method == "POST":
        # input teks
        if "teks" in request.form:
            teks_asli = request.form.get("teks", "")
            if teks_asli.strip():
                teks_preproses, hasil, skor = hybrid_predict(teks_asli)

        # upload excel
        if "file" in request.files:
            file = request.files["file"]
            if file.filename != "":
                try:
                    df = pd.read_excel(file)
                    if "komentar" in df.columns:
                        # optimasi: panggil hybrid_predict 1 kali per komentar
                        df[["Teks Preproses", "Hasil"]] = df["komentar"].apply(
                            lambda x: pd.Series(hybrid_predict(str(x))[:2])
                        )
                        tabel = df.to_html(classes="table table-striped table-bordered", index=False)
                    else:
                        tabel = "<p class='text-danger'>Kolom 'komentar' tidak ditemukan di file Excel.</p>"
                except Exception as e:
                    tabel = f"<p class='text-danger'>Terjadi kesalahan: {e}</p>"

    return render_template("index.html",
                           teks_asli=teks_asli,
                           teks_preproses=teks_preproses,
                           hasil=hasil,
                           skor=skor,
                           tabel=tabel)

if __name__ == "__main__":
    app.run(debug=True)
