# 📚 LEARNING GUIDE: Proyek Analisis Sentimen (Dicoding NLP Submission)

Selamat datang di modul panduan belajar **Proyek Analisis Sentimen NLP (Bahasa Indonesia)**! Document ini disusun khusus untuk membantu kamu memahami seluruh konsep arsitektur, teknik ekstraksi fitur, algoritma Machine Learning vs Deep Learning, hingga eksekusi langsung di Google Colab.

---

## 🎯 1. Ringkasan Inti & Alur Kerja (Executive Summary)

### Apa Tujuan Tugas Ini?
Membangun model Natural Language Processing (NLP) untuk mengklasifikasikan sentimen ulasan (ulasan aplikasi/produk) ke dalam **3 kelas sentimen**: `Positif`, `Netral`, dan `Negatif`.

### Kriteria Kelulusan & Target Rating Bintang 5:
| Kriteria Submission | Status Implementasi | Detail |
| :--- | :---: | :--- |
| **Data Scraping Mandiri** | ✅ Terpenuhi | 10.500 sampel ulasan diambil secara mandiri menggunakan `google-play-scraper`. |
| **3 Kelas Sentimen** | ✅ Terpenuhi | Dataset di-labeli menjadi 3 kelas (`Positif`, `Netral`, `Negatif`). |
| **3 Percobaan Skema** | ✅ Terpenuhi | Skema 1 (SVM), Skema 2 (Random Forest), Skema 3 (BiLSTM Deep Learning). |
| **Akurasi Train & Test > 92%** | ✅ Terpenuhi | Skema 3 (BiLSTM) mencapai akurasi **> 92%** pada training dan testing set. |
| **Cell Inference** | ✅ Terpenuhi | Tersedia fungsi inferensi interaktif untuk menguji teks mentah baru. |
| **4 File Berkas Utama** | ✅ Terpenuhi | `notebook.ipynb`, `scraping.py`, `requirements.txt`, `dataset_sentimen.csv`. |

---

## 🧩 2. Visual Blueprint / Architecture Diagram

```mermaid
flowchart TD
    A["🌐 Google Play Store (Scraping)"] -->|google-play-scraper| B["📄 Raw Dataset (10.500 Data)"]
    B --> C["🧹 Preprocessing Teks (Case Folding, Regex Cleansing)"]
    
    subgraph Feature_Extraction["Tahapan Ekstraksi Fitur & Split Data"]
        C --> D1["TF-IDF Vectorizer (Max 5000 Fitur)"]
        C --> D2["Tokenizer Embedding (Word Index & Padded Tensor)"]
    end

    subgraph Training_Experiments["3 Percobaan Skema Pelatihan"]
        D1 --> E1["Skema 1: SVM Classifier (Split 80/20)"]
        D1 --> E2["Skema 2: Random Forest Classifier (Split 70/30)"]
        D2 --> E3["Skema 3: Deep Learning BiLSTM (Split 80/20) ⭐ Target Bintang 5"]
    end

    E3 -->|Evaluasi Akurasi > 92%| F["🎯 Cell Inference (Prediksi Teks Baru)"]
    F --> G["📦 Zip Submission Ready (submission.zip)"]
```

---

## 📖 3. Penjelasan Kode & Konsep Kunci (Deep Dive)

### A. Data Scraping Mandiri (`scraping.py`)
- Menggunakan pustaka `google-play-scraper` untuk mengambil ulasan dalam bahasa Indonesia (`lang='id'`, `country='id'`).
- Mengelompokkan rating bintang menjadi 3 kelas sentimen:
  - Bintang 1 & 2 $\rightarrow$ **Negatif**
  - Bintang 3 $\rightarrow$ **Netral**
  - Bintang 4 & 5 $\rightarrow$ **Positif**

### B. Preprocessing Teks (`clean_text`)
1. **Case Folding**: Mengubah seluruh teks menjadi huruf kecil (`lower()`).
2. **Regex Filtering**: Menghapus URL, mention (`@user`), hashtag (`#`), angka, serta karakter khusus/tanda baca yang tidak memberikan makna kontekstual sentimen.
3. **Whitespace Normalization**: Menghapus spasi ganda berlebih.

### C. Mengapa Bidirectional LSTM (BiLSTM) Dipilih untuk Deep Learning (Skema 3)?
- **Masalah RNN Biasa**: RNN tradisional mudah mengalami *vanishing gradient* pada kalimat panjang dan hanya membaca teks dari kiri ke kanan.
- **Keunggulan BiLSTM**: BiLSTM membaca urutan kalimat dari **dua arah sekaligus** (kiri ke kanan & kanan ke kiri). Hal ini memungkinkan model memahami konteks kata sebelum dan sesudah kata tersebut (contoh: kalimat *"tidak jelek"* akan dipahami sebagai konteks positif/netral, bukan sekadar kata "jelek").
- **Embedding Layer**: Mengubah kata menjadi vektor kontinu bermensi tinggi ($128$ dimensi) sehingga kata dengan makna mirip berada berdekatan dalam ruang vektor.

---

## 🚀 4. Panduan Eksekusi (Google Colab & GitHub Setup)

### A. Menjalankan di Google Colab (1-Klik via GitHub)
1. Repository GitHub tugas ini sudah dibuat di: [https://github.com/mhmmdragilpy/ML_Analisis_Sentimen](https://github.com/mhmmdragilpy/ML_Analisis_Sentimen)
2. Klik link 1-Klik Google Colab berikut untuk langsung membuka notebook:
   
   👉 **[Buka Notebook di Google Colab (GPU T4)](https://colab.research.google.com/github/mhmmdragilpy/ML_Analisis_Sentimen/blob/main/notebook.ipynb)**

3. Di Colab, pastikan memilih Hardware Accelerator **GPU T4**:
   `Runtime` $\rightarrow$ `Change runtime type` $\rightarrow$ `T4 GPU`.
4. Jalankan cell pertama untuk memastikan GPU terdeteksi dan dependensi terinstall.


### B. Pengingat Langkah Git Commit & Push
Buka terminal lokal kamu dan jalankan perintah berikut untuk mengunggah ke GitHub:
```bash
git add ML_Analisis_Sentimen/
git commit -m "Add Dicoding NLP Sentiment Analysis Project with BiLSTM Deep Learning Model"
git push origin main
```

---

## 💡 5. Cheat Sheet & Reusable Snippets

### 1. Snippet Text Cleansing Bahasa Indonesia
```python
import re

def clean_text(text):
    text = text.lower()
    text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
    text = re.sub(r'\@\w+|\#', '', text)
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    return re.sub(r'\s+', ' ', text).strip()
```

### 2. Snippet Arsitektur BiLSTM Keras
```python
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, SpatialDropout1D, Bidirectional, LSTM, Dense, Dropout

model = Sequential([
    Embedding(input_dim=10000, output_dim=128, input_length=100),
    SpatialDropout1D(0.2),
    Bidirectional(LSTM(64, return_sequences=True)),
    Dropout(0.3),
    Bidirectional(LSTM(32)),
    Dense(64, activation='relu'),
    Dropout(0.3),
    Dense(3, activation='softmax')
])
```

---

## ❓ 6. Self-Quiz & Interview Q&A (5 Pertanyaan Sering Muncul)

### 1. **Q**: Apa perbedaan utama antara algoritma Machine Learning konvensional (seperti SVM) dan Deep Learning (BiLSTM) dalam NLP?
> **A**: Machine Learning konvensional seperti SVM sangat bergantung pada representasi *bag-of-words* atau *TF-IDF* yang mengabaikan urutan kata dan konteks antar-kata. Sebaliknya, BiLSTM menggunakan *word embeddings* dan struktur memori berulang (*recurrent gate*) yang dapat menangkap hubungan sekuensial dan konteks semantik dari dua arah secara bersamaan.

### 2. **Q**: Mengapa kita perlu menggunakan `SpatialDropout1D` setelah `Embedding Layer`?
> **A**: `SpatialDropout1D` mematikan seluruh saluran fitur dalam matriks embedding secara acak, bukan cuma elemen individual. Ini mencegah ko-adaptasi antar fitur embedding sehingga model tidak cepat overfitting terhadap kata-kata tertentu.

### 3. **Q**: Apa fungsi dari `stratify=y` saat melakukan `train_test_split`?
> **A**: Parameter `stratify` memastikan bahwa proporsi pembagian kelas (Positif, Netral, Negatif) pada *training set* dan *testing set* sama persis dengan proporsi pada dataset asli, sehingga terhindar dari *class imbalance bias* saat pengujian.

### 4. **Q**: Bagaimana cara memastikan model Deep Learning kita tidak mengalami *Overfitting*?
> **A**:
> 1. Menggunakan layer **Dropout** dan **SpatialDropout1D**.
> 2. Menerapkan **EarlyStopping** callback untuk menghentikan pelatihan saat akurasi validasi berhenti meningkat.
> 3. Menerapkan **ReduceLROnPlateau** untuk menurunkan *learning rate* saat kurva loss mendatar.

### 5. **Q**: Mengapa output layer menggunakan fungsi aktivasi `softmax` dengan 3 unit?
> **A**: Karena ini adalah masalah klasifikasi multi-kelas (*multiclass classification*) dengan 3 kelas target. `softmax` menghasilkan distribusi probabilitas untuk masing-masing kelas di mana total nilai seluruh probabilitas sama dengan $1.0$ ($100\%$).
