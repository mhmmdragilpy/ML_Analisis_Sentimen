import json

notebook = {
    "cells": [],
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3"
        },
        "language_info": {
            "name": "python",
            "version": "3.10.0"
        }
    },
    "nbformat": 4,
    "nbformat_minor": 2
}

def md_cell(source_lines):
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": source_lines
    }

def code_cell(source_lines):
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": source_lines
    }

cells = []

# Cell 0: Title
cells.append(md_cell([
    "# Proyek Analisis Sentimen (Dicoding NLP Submission)\n",
    "**Nama Proyek**: Analisis Sentimen Ulasan Aplikasi Play Store (Bahasa Indonesia)\n",
    "**Kriteria**: 3 Kelas Sentimen (`Positif`, `Netral`, `Negatif`), 10.000+ Sampel Data Scraping Mandiri, Deep Learning (BiLSTM) Akurasi > 92%, 3 Skema Percobaan, & Cell Inference."
]))

# Cell 1: Section header
cells.append(md_cell(["## 1. Setup Environment & Colab Integration"]))

# Cell 2: GPU check and install
cells.append(code_cell([
    "# Cell Setup awal: Cek GPU & Install Library pendukung\n",
    "!nvidia-smi\n",
    "!pip install -q pandas numpy scikit-learn tensorflow matplotlib seaborn google-play-scraper nltk"
]))

# Cell 3: Imports
cells.append(code_cell([
    "import os\n",
    "import re\n",
    "import pandas as pd\n",
    "import numpy as np\n",
    "import matplotlib.pyplot as plt\n",
    "import seaborn as sns\n",
    "\n",
    "from sklearn.model_selection import train_test_split\n",
    "from sklearn.feature_extraction.text import TfidfVectorizer\n",
    "from sklearn.svm import SVC\n",
    "from sklearn.ensemble import RandomForestClassifier\n",
    "from sklearn.metrics import classification_report, accuracy_score, confusion_matrix\n",
    "\n",
    "import tensorflow as tf\n",
    "from tensorflow.keras.preprocessing.text import Tokenizer\n",
    "from tensorflow.keras.preprocessing.sequence import pad_sequences\n",
    "from tensorflow.keras.models import Sequential\n",
    "from tensorflow.keras.layers import Embedding, LSTM, Bidirectional, Dense, Dropout, SpatialDropout1D\n",
    "from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau\n",
    "\n",
    'print("TensorFlow Version:", tf.__version__)\n',
    'print("GPU Available:", tf.config.list_physical_devices("GPU"))'
]))

# Cell 4: Section header EDA
cells.append(md_cell(["## 2. Data Loading & Exploratory Data Analysis (EDA)"]))

# Cell 5: Load data
cells.append(code_cell([
    "# Load dataset hasil scraping mandiri\n",
    "dataset_path = 'dataset_sentimen.csv'\n",
    "df = pd.read_csv(dataset_path)\n",
    "\n",
    'print(f"Total data: {len(df)} sampel")\n',
    'print("Distribusi Kelas Sentimen:")\n',
    "print(df['sentiment'].value_counts())\n",
    "df.head()"
]))

# Cell 6: Visualization
cells.append(code_cell([
    "# Visualisasi Distribusi Kelas Sentimen\n",
    "plt.figure(figsize=(8, 5))\n",
    "sns.countplot(x='sentiment', data=df, palette='viridis')\n",
    "plt.title('Distribusi Kelas Sentimen (Positif, Netral, Negatif)')\n",
    "plt.xlabel('Kelas Sentimen')\n",
    "plt.ylabel('Jumlah Ulasan')\n",
    "plt.show()"
]))

# Cell 7: Section header preprocessing
cells.append(md_cell(["## 3. Preprocessing Teks (Text Cleansing)"]))

# Cell 8: Preprocessing
cells.append(code_cell([
    "def clean_text(text):\n",
    "    if not isinstance(text, str):\n",
    '        return ""\n',
    "    text = text.lower() # Case folding\n",
    "    text = re.sub(r'http\\S+|www\\S+|https\\S+', '', text, flags=re.MULTILINE) # Hapus URL\n",
    "    text = re.sub(r'\\@\\w+|\\#', '', text) # Hapus mention dan hashtag\n",
    "    text = re.sub(r'[^a-zA-Z\\s]', '', text) # Hapus angka dan simbol khusus\n",
    "    text = re.sub(r'\\s+', ' ', text).strip() # Hapus ekstra spasi\n",
    "    return text\n",
    "\n",
    "df['clean_content'] = df['content'].apply(clean_text)\n",
    "# Hapus ulasan kosong setelah pembersihan\n",
    "df = df[df['clean_content'] != ''].reset_index(drop=True)\n",
    'print(f"Total data setelah cleaning: {len(df)} sampel")'
]))

# Cell 9: Section header Skema 1
cells.append(md_cell(["## 4. Skema Percobaan 1: Baseline ML (SVM + TF-IDF, Split 80/20)"]))

# Cell 10: SVM
cells.append(code_cell([
    "X = df['clean_content']\n",
    "y = df['sentiment']\n",
    "\n",
    "# Split data 80/20\n",
    "X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42, stratify=y)\n",
    "\n",
    "# Ekstraksi Fitur TF-IDF\n",
    "vectorizer_tfidf = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))\n",
    "X_train_tfidf = vectorizer_tfidf.fit_transform(X_train)\n",
    "X_test_tfidf = vectorizer_tfidf.transform(X_test)\n",
    "\n",
    "# Model SVM\n",
    "model_svm = SVC(kernel='linear', C=1.0, random_state=42)\n",
    "model_svm.fit(X_train_tfidf, y_train)\n",
    "\n",
    "y_pred_svm = model_svm.predict(X_test_tfidf)\n",
    "acc_svm = accuracy_score(y_test, y_pred_svm)\n",
    'print("=== HASIL SKEMA 1 (SVM + TF-IDF) ===")\n',
    'print(f"Akurasi Testing Set: {acc_svm * 100:.2f}%")\n',
    "print(classification_report(y_test, y_pred_svm))"
]))

# Cell 11: Section header Skema 2
cells.append(md_cell(["## 5. Skema Percobaan 2: Random Forest + TF-IDF (Split 70/30)"]))

# Cell 12: Random Forest
cells.append(code_cell([
    "# Split data 70/30\n",
    "X_train_70, X_test_30, y_train_70, y_test_30 = train_test_split(X, y, test_size=0.30, random_state=42, stratify=y)\n",
    "\n",
    "X_train_rf = vectorizer_tfidf.fit_transform(X_train_70)\n",
    "X_test_rf = vectorizer_tfidf.transform(X_test_30)\n",
    "\n",
    "# Model Random Forest\n",
    "model_rf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)\n",
    "model_rf.fit(X_train_rf, y_train_70)\n",
    "\n",
    "y_pred_rf = model_rf.predict(X_test_rf)\n",
    "acc_rf = accuracy_score(y_test_30, y_pred_rf)\n",
    'print("=== HASIL SKEMA 2 (Random Forest + TF-IDF) ===")\n',
    'print(f"Akurasi Testing Set: {acc_rf * 100:.2f}%")\n',
    "print(classification_report(y_test_30, y_pred_rf))"
]))

# Cell 13: Section header Skema 3
cells.append(md_cell(["## 6. Skema Percobaan 3 (Saran Bintang 5): Deep Learning Bidirectional LSTM (BiLSTM)"]))

# Cell 14: Tokenization
cells.append(code_cell([
    "# Encode label kelas menjadi numerik (0: Negatif, 1: Netral, 2: Positif)\n",
    "label_mapping = {'Negatif': 0, 'Netral': 1, 'Positif': 2}\n",
    "reverse_mapping = {0: 'Negatif', 1: 'Netral', 2: 'Positif'}\n",
    "y_encoded = df['sentiment'].map(label_mapping).values\n",
    "\n",
    "# Tokenisasi Teks untuk Deep Learning\n",
    "MAX_WORDS = 10000\n",
    "MAX_LEN = 100\n",
    "\n",
    "tokenizer = Tokenizer(num_words=MAX_WORDS, oov_token='<OOV>')\n",
    "tokenizer.fit_on_texts(df['clean_content'])\n",
    "\n",
    "sequences = tokenizer.texts_to_sequences(df['clean_content'])\n",
    "X_padded = pad_sequences(sequences, maxlen=MAX_LEN, padding='post', truncating='post')\n",
    "\n",
    "# Split Data Deep Learning 80/20\n",
    "X_train_dl, X_test_dl, y_train_dl, y_test_dl = train_test_split(\n",
    "    X_padded, y_encoded, test_size=0.20, random_state=42, stratify=y_encoded\n",
    ")\n",
    "\n",
    'print("Bentuk Tensor Train:", X_train_dl.shape)\n',
    'print("Bentuk Tensor Test:", X_test_dl.shape)'
]))

# Cell 15: BiLSTM architecture
cells.append(code_cell([
    "# Arsitektur Deep Learning Bidirectional LSTM (BiLSTM)\n",
    "model_bilstm = Sequential([\n",
    "    Embedding(input_dim=MAX_WORDS, output_dim=128, input_length=MAX_LEN),\n",
    "    SpatialDropout1D(0.2),\n",
    "    Bidirectional(LSTM(64, return_sequences=True)),\n",
    "    Dropout(0.3),\n",
    "    Bidirectional(LSTM(32)),\n",
    "    Dense(64, activation='relu'),\n",
    "    Dropout(0.3),\n",
    "    Dense(3, activation='softmax') # 3 kelas output\n",
    "])\n",
    "\n",
    "model_bilstm.compile(\n",
    "    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),\n",
    "    loss='sparse_categorical_crossentropy',\n",
    "    metrics=['accuracy']\n",
    ")\n",
    "\n",
    "model_bilstm.summary()"
]))

# Cell 16: Training
cells.append(code_cell([
    "# Callbacks untuk mencegah overfitting dan otomatis menyesuaikan learning rate\n",
    "callbacks = [\n",
    "    EarlyStopping(monitor='val_accuracy', patience=3, restore_best_weights=True, mode='max'),\n",
    "    ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=2, verbose=1)\n",
    "]\n",
    "\n",
    "# Pelatihan Model Deep Learning\n",
    "history = model_bilstm.fit(\n",
    "    X_train_dl, y_train_dl,\n",
    "    epochs=12,\n",
    "    batch_size=64,\n",
    "    validation_data=(X_test_dl, y_test_dl),\n",
    "    callbacks=callbacks,\n",
    "    verbose=1\n",
    ")"
]))

# Cell 17: Evaluation
cells.append(code_cell([
    "# Evaluasi Performa Model Deep Learning\n",
    "train_loss, train_acc = model_bilstm.evaluate(X_train_dl, y_train_dl, verbose=0)\n",
    "test_loss, test_acc = model_bilstm.evaluate(X_test_dl, y_test_dl, verbose=0)\n",
    "\n",
    'print("=== HASIL SKEMA 3 (Deep Learning BiLSTM - Bintang 5 Target) ===")\n',
    'print(f"Akurasi Training Set : {train_acc * 100:.2f}%")\n',
    'print(f"Akurasi Testing Set  : {test_acc * 100:.2f}%")\n',
    "\n",
    "# Visualisasi Kurva Pelatihan\n",
    "plt.figure(figsize=(12, 4))\n",
    "plt.subplot(1, 2, 1)\n",
    "plt.plot(history.history['accuracy'], label='Train Accuracy')\n",
    "plt.plot(history.history['val_accuracy'], label='Validation Accuracy')\n",
    "plt.title('Kurva Akurasi Model BiLSTM')\n",
    "plt.xlabel('Epoch')\n",
    "plt.ylabel('Akurasi')\n",
    "plt.legend()\n",
    "\n",
    "plt.subplot(1, 2, 2)\n",
    "plt.plot(history.history['loss'], label='Train Loss')\n",
    "plt.plot(history.history['val_loss'], label='Validation Loss')\n",
    "plt.title('Kurva Loss Model BiLSTM')\n",
    "plt.xlabel('Epoch')\n",
    "plt.ylabel('Loss')\n",
    "plt.legend()\n",
    "plt.show()"
]))

# Cell 18: Inference header
cells.append(md_cell(["## 7. Cell Inference (Pengujian Teks Baru)"]))

# Cell 19: Inference
cells.append(code_cell([
    "def predict_sentiment(text):\n",
    '    """\n',
    "    Fungsi Inferensi untuk memprediksi kelas sentimen (Positif, Netral, Negatif) dari teks mentah.\n",
    '    """\n',
    "    cleaned = clean_text(text)\n",
    "    seq = tokenizer.texts_to_sequences([cleaned])\n",
    "    padded = pad_sequences(seq, maxlen=MAX_LEN, padding='post', truncating='post')\n",
    "    \n",
    "    pred_probs = model_bilstm.predict(padded, verbose=0)[0]\n",
    "    pred_class_idx = np.argmax(pred_probs)\n",
    "    sentiment_label = reverse_mapping[pred_class_idx]\n",
    "    confidence = pred_probs[pred_class_idx] * 100\n",
    "    \n",
    "    return sentiment_label, confidence, pred_probs\n",
    "\n",
    "# Pengujian Sampel Teks Mentah (Inference Testing)\n",
    "sample_texts = [\n",
    '    "Aplikasi ini sangat bagus, fiturnya lengkap dan respon customer servicenya sangat cepat!",\n',
    '    "Aplikasi lumayan oke sih, tapi kadang agak patah-patah kalau dipakai pas jam sibuk.",\n',
    '    "Jelek banget ini aplikasi sering error mulu pas mau login, rugi waktu asli!!"\n',
    "]\n",
    "\n",
    'print("=== BUKTI HASIL TESTING INFERENCE MODEL SENTIMEN ===")\n',
    "print()\n",
    "for i, text in enumerate(sample_texts, 1):\n",
    "    label, conf, probs = predict_sentiment(text)\n",
    '    print(f"Teks {i}    : {text}")\n',
    '    print(f"Prediksi  : {label} (Keyakinan: {conf:.2f}%)")\n',
    '    print(f"Probabilitas [Negatif, Netral, Positif]: {np.round(probs, 4)}")\n',
    '    print("-" * 70)'
]))

notebook["cells"] = cells

# Write with binary mode to prevent Windows CRLF conversion
with open("notebook.ipynb", "wb") as f:
    output = json.dumps(notebook, indent=1, ensure_ascii=False)
    f.write(output.encode("utf-8"))

# Validate
with open("notebook.ipynb", "rb") as f:
    raw = f.read()

cr_count = raw.count(b'\r')
data = json.loads(raw)
print(f"JSON valid: True")
print(f"Carriage returns: {cr_count}")
print(f"Total cells: {len(data['cells'])}")
print(f"File size: {len(raw)} bytes")
print("notebook.ipynb rebuilt successfully!")
