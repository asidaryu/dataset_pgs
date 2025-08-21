import re
import pickle
import nltk
import pandas as pd
from sklearn.naive_bayes import MultinomialNB
from nltk.tokenize import word_tokenize
nltk.download('punkt_tab')
from sklearn.model_selection import train_test_split
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
from sklearn.feature_extraction.text import CountVectorizer
from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory
from sklearn.metrics import accuracy_score, classification_report

# 1. Load data
df = pd.read_csv('upload/pgs_data_ulasan.csv') 

# 2. Preprocessing sederhana
df.dropna(subset=['Ulasan'], inplace=True)

df['Aspek'] = df['Aspek'].str.strip()

factory = StopWordRemoverFactory()
stopword_remover = factory.create_stop_word_remover()

stemmer_factory = StemmerFactory()
stemmer = stemmer_factory.create_stemmer()

# Fungsi preprocessing
def preprocess(teks):
    teks = teks.lower()  # ubah ke huruf kecil
    teks = re.sub(r"http\S+|www\S+|https\S+", '', teks)  # hapus URL
    teks = re.sub(r'@\w+|#\w+', '', teks)  # hapus mention dan hashtag
    teks = re.sub(r'[^a-zA-Z0-9\s]', '', teks)  # hapus tanda baca
    teks = re.sub(r'\s+', ' ', teks).strip()  # hapus spasi berlebih
    tokens = word_tokenize(teks)
    teks = ' '.join(tokens)
    teks = stopword_remover.remove(teks)
    teks = stemmer.stem(teks)
    return teks

# Terapkan preprocessing
df['clean_text'] = df['Ulasan'].astype(str).apply(preprocess)

# 3. Vectorization & training untuk sentimen
# untuk aspek
X = df['clean_text']
y_aspek = df['Aspek'] 

X_train_a, X_test_a, y_train_a, y_test_a = train_test_split(
    X, y_aspek, test_size=0.2, random_state=42)

vectorizer_aspek = CountVectorizer()
X_train_aspek_vectorized = vectorizer_aspek.fit_transform(X_train_a)
X_test_aspek_vectorized = vectorizer_aspek.transform(X_test_a)

model_aspek = MultinomialNB()
model_aspek.fit(X_train_aspek_vectorized, y_train_a)

# untuk sentimen
X = df['clean_text']
y_sentimen = df['Sentimen']

X_train_s, X_test_s, y_train_s, y_test_s = train_test_split(
    X, y_sentimen, test_size=0.2, random_state=42
)

vectorizer_sentimen = CountVectorizer()
X_train_sentimen_vectorized = vectorizer_sentimen.fit_transform(X_train_s)
X_test_sentimen_vectorized = vectorizer_sentimen.transform(X_test_s)

model_sentimen = MultinomialNB()
model_sentimen.fit(X_train_sentimen_vectorized, y_train_s)

# 6. Prediksi sentimen
y_pred_aspek = model_aspek.predict(X_test_aspek_vectorized)
y_pred_sentimen = model_sentimen.predict(X_test_sentimen_vectorized)

# 7. Evaluasi
# untuk aspek
accuracy_aspek = accuracy_score(y_test_a, y_pred_aspek)
print(f'Akurasi Model Aspek: {accuracy_aspek * 100:.2f}%')
print("Laporan Klasifikasi Model Aspek:")
print(classification_report(y_test_a, y_pred_aspek, zero_division=0))

# untuk sentimen
print("Evaluasi Sentimen (MNB):")
print(f"Akurasi: {accuracy_score(y_test_s, y_pred_sentimen) * 100:.2f}%")
print(classification_report(y_test_s, y_pred_sentimen, zero_division=0))

# 8. Simpan ke file .pkl
with open('model/model_aspek.pkl', 'wb') as f:
    pickle.dump(model_aspek, f)

with open('model/vectorizer_aspek.pkl', 'wb') as f:
    pickle.dump(vectorizer_aspek, f)

with open('model/model_sentimen.pkl', 'wb') as f:
    pickle.dump(model_sentimen, f)

with open('model/vectorizer_sentimen.pkl', 'wb') as f:
    pickle.dump(vectorizer_sentimen, f)

print("Model dan vectorizer berhasil disimpan!")
