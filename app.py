import matplotlib
matplotlib.use('Agg') 

import os
import re
import base64
import pickle
import datetime
import pandas as pd
import mysql.connector
from io import BytesIO
import matplotlib.pyplot as plt
from collections import Counter
from nltk.tokenize import word_tokenize
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
from sklearn.feature_extraction.text import CountVectorizer
from werkzeug.security import check_password_hash, generate_password_hash
from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory
from flask import Flask, render_template, request, redirect, session, send_file, url_for

app = Flask(__name__)
app.secret_key = 'your_secret_key'

# Cek folder model
if not os.path.exists('model'):
    os.makedirs('model')

# === Preprocessing Function ===
factory = StopWordRemoverFactory()
stopword_remover = factory.create_stop_word_remover()

stemmer_factory = StemmerFactory()
stemmer = stemmer_factory.create_stemmer()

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

# === Load Model & Vectorizer ===
try:
    # aspek
    with open('model/model_aspek.pkl', 'rb') as f:
        model_aspek = pickle.load(f)
    with open('model/vectorizer_aspek.pkl', 'rb') as f:
        vectorizer_aspek = pickle.load(f)
    
    # sentimen
    with open('model/model_sentimen.pkl', 'rb') as f:
        model_sentimen = pickle.load(f)
    with open('model/vectorizer_sentimen.pkl', 'rb') as f:
        vectorizer_sentimen = pickle.load(f)

except Exception as e:
    print("Gagal memuat model/vectorizer:", e)
    exit()

# === Koneksi ke MySQL ===
def get_db_connection():
    return mysql.connector.connect(
        host='localhost',
        user='root',
        password='',
        database='ulasan_pgs'
    )

# === Routes ===
@app.route('/')
def home():
    return redirect('/login')

@app.route('/register', methods=['GET', 'POST'])
def register():
    username = request.form['username']
    email = request.form['email']
    password = request.form['password']
    hashed_password = generate_password_hash(password)

    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("INSERT INTO users (username, email, password, role) VALUES (%s, %s, %s, %s)",
                   (username, email, hashed_password, 'user'))
    conn.commit()
    conn.close()
    
    return redirect('/login')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username_or_email = request.form['username']
        password = request.form['password']

        conn = get_db_connection()
        cursor = conn.cursor(dictionary=True)
        cursor.execute("SELECT * FROM users WHERE username = %s OR email = %s", (username_or_email, username_or_email))
        user = cursor.fetchone()
        conn.close()

        print("User ditemukan:", user)

        if user and check_password_hash(user['password'], password):
            session['logged_in'] = True
            session['username'] = user['username']
            session['role'] = user['role']
            session['email'] = user['email'] 
            session['id_user'] = user['id_user']
            print("Session role set to:", session['role'])

            if user['role'] == 'admin':
                return redirect('/dashboard')
            elif user['role'] == 'user':
                return redirect('/input')
        else:
            print("Password hash check:", check_password_hash(user['password'], password) if user else "User tidak ditemukan")
            return render_template('login.html', error='Login gagal')
        
    return render_template('login.html')

@app.route('/input', methods=['GET', 'POST'])
def input():
    if not session.get('logged_in'):
        return redirect('/login')
    
    role = session.get('role')
    email = session.get('email')
    id_user = session.get('id_user') 

    ulasan = None
    aspek = None
    sentimen = None

    if request.method == 'POST':
        nama = request.form['nama']
        ulasan = request.form['ulasan']

        if not nama.strip():
            return "Nama tidak boleh kosong", 400
        if not ulasan.strip():
            return "Ulasan tidak boleh kosong", 400

        ulasan_bersih = preprocess(ulasan)
        # aspek
        ulasan_vector_aspek = vectorizer_aspek.transform([ulasan_bersih])
        aspek = str(model_aspek.predict(ulasan_vector_aspek)[0])

        # sentimen
        ulasan_vector_sentimen = vectorizer_sentimen.transform([ulasan_bersih])
        sentimen = str(model_sentimen.predict(ulasan_vector_sentimen)[0])

        tanggal = datetime.datetime.now().strftime('%Y-%m-%d')

        conn = get_db_connection()
        cursor = conn.cursor()

        # Cek apakah ulasan sudah ada untuk user yang sama
        cursor.execute("""
            SELECT COUNT(*) FROM pengunjung
            WHERE id_user = %s AND ulasan = %s
        """, (id_user, ulasan))
        sudah_ada = cursor.fetchone()[0]

        if sudah_ada > 0:
            conn.close()
            return "Ulasan yang sama sudah pernah dikirim.", 400
        
        # Simpan ulasan jika belum ada
        cursor.execute("""
            INSERT INTO pengunjung (id_user, email, nama, ulasan, aspek, sentimen, tanggal)
            VALUES (%s, %s, %s, %s, %s, %s, %s)
        """, (id_user, email, nama, ulasan, aspek, sentimen, tanggal))
        conn.commit()
        conn.close()

        return render_template('input.html', ulasan=ulasan, aspek=aspek, sentimen=sentimen)
    
    elif role == 'user':
            return render_template('input.html')
    
    else:
        return "Akses ditolak", 403
    
@app.route('/history', methods=['GET'])
def history():
    if not session.get('logged_in'):
        return redirect('/login')
    
    id_user = session.get('id_user')

    conn = get_db_connection()
    cursor = conn.cursor(dictionary=True)
    cursor.execute("SELECT * FROM pengunjung WHERE id_user = %s ORDER BY tanggal DESC", (id_user,))
    ulasan_user = cursor.fetchall()
    conn.close()

    return render_template('history.html', ulasan=ulasan_user)

@app.route('/edit-ulasan/<int:id_pengunjung>', methods=['GET', 'POST'])
def edit_ulasan(id_pengunjung):
    if not session.get('logged_in'):
        return redirect('/login')
    
    id_user = session.get('id_user') 
    conn = get_db_connection()
    cursor = conn.cursor(dictionary=True)

    if request.method == 'POST':
        nama = request.form['nama']
        new_ulasan = request.form['ulasan']
        ulasan_bersih = preprocess(new_ulasan)
        v_aspek = vectorizer_aspek.transform([ulasan_bersih])
        aspek = str(model_aspek.predict(v_aspek)[0])
        v_sentimen = vectorizer_sentimen.transform([ulasan_bersih])
        sentimen = str(model_sentimen.predict(v_sentimen)[0])

        cursor.execute("""
            UPDATE pengunjung 
            SET nama=%s, ulasan=%s, aspek=%s, sentimen=%s 
            WHERE id_pengunjung=%s AND id_user=%s
        """, (nama, new_ulasan, aspek, sentimen, id_pengunjung, session['id_user']))
        conn.commit()
        conn.close()
        return redirect('/history')

    cursor.execute("SELECT * FROM pengunjung WHERE id_pengunjung = %s AND id_user = %s", (id_pengunjung, session.get('id_user')))
    data = cursor.fetchone()
    conn.close()
    return render_template('edit_ulasan.html', data=data)

@app.route('/delete-ulasan/<int:id_pengunjung>')
def delete_ulasan (id_pengunjung):
    if not session.get('logged_in'):
        return redirect('/login')

    id_user = session.get('id_user') 
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("DELETE FROM pengunjung WHERE id_pengunjung = %s AND id_user = %s", (id_pengunjung, id_user))
    conn.commit()
    conn.close()
    return redirect('/history')

@app.route('/dashboard', methods=['GET'])
def dashboard():
    conn = get_db_connection()
    cursor = conn.cursor(dictionary=True)

    today = datetime.date.today()

    cursor.execute("SELECT * FROM pengunjung WHERE tanggal = %s", (today,))
    data = cursor.fetchall()

    conn.close()

    # Filter dan hitung
    positif = [d['aspek'] for d in data if d['sentimen'].lower() == 'positif']
    negatif = [d['aspek'] for d in data if d['sentimen'].lower() == 'negatif']
    netral = [d['aspek'] for d in data if d['sentimen'].lower() == 'netral']

    return render_template(
        'dashboard.html',
        count_positif=len(positif),
        count_negatif=len(negatif),
        count_netral=len(netral),
        positif=Counter(positif),
        negatif=Counter(negatif),
        netral=Counter(netral),
        review_data=data,
        now=today,
    )

@app.route('/user', methods=['GET'])
def user():
    conn = get_db_connection()
    cursor = conn.cursor(dictionary=True)  # agar hasilnya berupa dict
    cursor.execute("SELECT id_user, email FROM users")
    users = cursor.fetchall()
    conn.close()

    return render_template('user.html', users=users) 

@app.route('/edit-user/<int:id_user>', methods=['GET', 'POST'])
def edit_user(id_user):
    if not session.get('logged_in') or session.get('role') != 'admin':
        return redirect('/login')

    conn = get_db_connection()
    cursor = conn.cursor(dictionary=True)

    if request.method == 'POST':
        # Ambil data dari form
        username = request.form['username']
        email = request.form['email']
        role = request.form['role']

        # Update ke database
        query = 'UPDATE users SET username = %s, email = %s, role = %s WHERE id_user = %s'
        cursor.execute(query, (username, email, role, id_user))
        conn.commit()
        conn.close()
        return redirect(url_for('user'))

    # GET method - ambil data user untuk ditampilkan di form edit
    cursor.execute('SELECT * FROM users WHERE id_user = %s', (id_user,))
    user = cursor.fetchone()
    conn.close()

    if not user:
        return "User not found", 404

    return render_template('edit_user.html', user=user)

@app.route('/delete-user/<int:id_user>', methods=['GET'])
def delete_user(id_user):
    if not session.get('logged_in') or session.get('role') != 'admin':
        return redirect('/login')

    conn = get_db_connection()  # fungsi koneksi yang sudah kamu pakai sebelumnya
    cursor = conn.cursor()
    cursor.execute("DELETE FROM users WHERE id_user = %s", (id_user,))
    conn.commit()
    conn.close()

    return redirect('/user')

@app.route('/data', methods=['GET'])
def data():
    # Ambil filter dari URL
    aspek_filter = request.args.get('aspek')
    sentimen_filter = request.args.get('sentimen')

    # Koneksi dan query data
    conn = get_db_connection()
    cursor = conn.cursor(dictionary=True)
    
    #Query dasar
    query = "SELECT * FROM pengunjung"
    conditions = []
    params = []

    if aspek_filter:
        conditions.append("aspek = %s")
        params.append(aspek_filter)
    if sentimen_filter:
        conditions.append("sentimen = %s")
        params.append(sentimen_filter)

    if conditions:
        query += " WHERE " + " AND ".join(conditions)

    cursor.execute(query, params)
    rows = cursor.fetchall()
    conn.close()

    # Proses data menjadi DataFrame
    df = pd.DataFrame(rows)

    # Buat grafik distribusi aspek
    plt.clf()
    img = BytesIO()
    
    if not df.empty:
        df['aspek'].value_counts().plot(kind='bar', title='Distribusi Aspek')
        plt.tight_layout()
        plt.savefig(img, format='png')
        img.seek(0)
        grafik_url = base64.b64encode(img.getvalue()).decode()
    else:
        grafik_url = None

    return render_template('data.html', data=df.to_dict(orient='records'), grafik_url=grafik_url)

@app.route('/download', methods=['GET', 'POST'])
def download():
    if request.method == 'POST':
        tanggal = request.form.get('tanggal')
        
        if not tanggal:
            return render_template('download.html', error="Tanggal harus diisi.")

        # Format tanggal dari input (misal: 2024-05-01)
        try:
            tanggal = datetime.datetime.strptime(tanggal, '%Y-%m-%d').date()
        except ValueError:
            return render_template('download.html', error="Format tanggal tidak valid.")

        # Query data sesuai tanggal
        conn = get_db_connection()
        cursor = conn.cursor(dictionary=True)
        query = "SELECT * FROM pengunjung WHERE tanggal = %s"
        cursor.execute(query, (tanggal,))
        rows = cursor.fetchall()
        conn.close()

        if not rows:
            return render_template('download.html', error="Tidak ada data untuk tanggal tersebut.")

        # Simpan ke CSV dalam memory (tanpa file fisik)
        df = pd.DataFrame(rows)
        output = BytesIO()
        df.to_csv(output, index=False, encoding='utf-8')
        output.seek(0)

        filename = f"ulasan_{tanggal}.csv"
        return send_file(output, mimetype='text/csv', as_attachment=True, download_name=filename)

    # Jika GET request
    return render_template('download.html')

@app.route('/logout')
def logout():
    session.clear()
    return redirect('/login')

if __name__ == '__main__':
    app.run(debug=True)
