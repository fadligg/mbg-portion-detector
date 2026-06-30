import streamlit as st
import tensorflow as tf
from PIL import Image
import numpy as np

# 1. Konfigurasi Halaman (Harus diletakkan paling atas)
st.set_page_config(
    page_title="Deteksi Porsi MBG",
    page_icon="🍱",
    layout="centered" # Agar tampilan mekar ke samping di layar besar
)

# 2. Load Model 
@st.cache_resource
def load_model():
    return tf.keras.models.load_model('Model_MBG_FineTuned_Terbaik.h5')

model = load_model()

# --- BAGIAN HEADER ---
st.title("🍱 Sistem Cerdas Deteksi Porsi MBG")
st.markdown("##### *Otomatisasi Quality Control Program Makan Bergizi Gratis menggunakan Artificial Intelligence*")
st.divider() # Garis pembatas elegan

# --- MEMBUAT 3 TAB SUPAYA RAPI ---
tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "📸 Evaluasi Foto", 
    "📖 Latar Belakang", 
    "🧠 Algoritma", 
    "📊 Interpretasi Model", 
    "🚀 Saran Pengembangan", 
    "👥 Tentang Kami"
])

# ==========================================
# TAB 1: APLIKASI UTAMA (UPLOAD & HASIL)
# ==========================================
with tab1:
    st.write("Silakan unggah foto kotak makan siang untuk dievaluasi.")
    
    # Membagi layar jadi 2 kolom (Kiri untuk Upload/Foto, Kanan untuk Hasil)
    col1, col2 = st.columns([1, 1]) 
    
    with col1:
        uploaded_file = st.file_uploader("Pilih foto makanan (JPG/PNG)...", type=["jpg", "jpeg", "png"])
        
    if uploaded_file is not None:
        image = Image.open(uploaded_file).convert('RGB')
        
        with col1:
            # FIX WARNING: Menggunakan use_container_width
            st.image(image, caption='Foto Dokumentasi', use_container_width=True)
        
        with col2:
            st.markdown("### 📊 Hasil Analisis AI")
            
            # Efek loading yang estetik
            with st.spinner('Memindai tekstur dan kepadatan gizi...'):
                img_resized = image.resize((224, 224))
                img_array = np.array(img_resized) / 255.0 
                img_array = np.expand_dims(img_array, axis=0) 
                
                prediction = model.predict(img_array)[0][0]
                
                # Menampilkan kartu hasil (Success / Error box)
                if prediction > 0.5:
                    st.success("✅ **STATUS: PORSI LENGKAP**")
                    st.info(f"**Skor Keyakinan AI: {prediction * 100:.2f}%**\n\nKepadatan makanan dalam batas aman. Dokumentasi disetujui.")
                else:
                    st.error("⚠️ **STATUS: PORSI KURANG**")
                    st.warning(f"**Skor Keyakinan AI: {(1 - prediction) * 100:.2f}%**\n\nSistem mendeteksi dominasi area kosong pada kotak makan. Memerlukan peninjauan manual oleh Auditor.")

# ==========================================
# TAB 2: LATAR BELAKANG
# ==========================================
with tab2:
    st.header("📖 Mengapa Sistem Ini Dibuat?")
    st.markdown("""
    Dalam pelaksanaan program berskala nasional seperti **Makan Bergizi Gratis (MBG)**, pendistribusian jutaan kotak makanan wajib disertai bukti dokumentasi foto untuk pertanggungjawaban dana. 
    
    **Masalah (Bottleneck):**
    Proses *Quality Control* (QC) sangat lambat jika mengandalkan tenaga manusia. Cukup sulit bagi auditor untuk mengecek kesesuaian porsi puluhan ribu foto setiap harinya secara manual tanpa mengalami kelelahan mata (*human error*).
    
    **Solusi yang Ditawarkan:**
    Aplikasi ini bertindak sebagai **"Auditor Visual Otomatis"**. Sistem secara instan menyeleksi semua foto harian dan hanya memberikan **Alarm Merah** pada porsi yang terdeteksi mencurigakan/kurang. Hal ini memangkas waktu kerja auditor manusia hingga lebih dari 90%, karena mereka cukup meninjau foto yang bermasalah saja.
    """)

# ==========================================
# TAB 3: ALGORITMA & CARA KERJA
# ==========================================
with tab3:
    st.header("🧠 Dapur Pacu Kecerdasan Buatan")
    
    st.subheader("1. Algoritma Hybrid")
    st.markdown("""
    Sistem ini dibangun secara cerdas dan efisien tanpa melakukan *manual labeling* yang menguras biaya, dengan menggabungkan dua model:
    * **OpenAI CLIP (Zero-Shot Vision-Language):** Digunakan di tahap awal untuk melabeli 2.000 dataset gambar secara otomatis menjadi kelas "Lengkap" atau "Kurang" murni dari pemahaman teks.
    * **MobileNetV2 (Transfer Learning):** Algoritma *Convolutional Neural Network* (CNN) utama. Dipilih karena sifatnya yang ringan (*mobile-ready*) namun sangat ganas membedah fitur gambar. Di *fine-tuning* secara khusus sehingga mencapai akurasi *testing* **94%**.
    """)

    st.divider()

    st.subheader("2. Alur Pembuatan Proyek (Pipeline)")
    
    # Menggunakan expander agar tampilan tetap rapi dan bisa di-klik untuk detailnya
    with st.expander("Tahap 1: Ekstraksi Data Fleksibel & Preprocessing"):
        st.markdown("""
        * **Masalah:** Dataset mentah dari berbagai provinsi memiliki struktur folder yang tidak konsisten (ada yang menggunakan sub-folder `Gambar`, `Image`, dll).
        * **Solusi:** Menggunakan pustaka `glob` secara rekursif untuk menembus semua lapisan direktori dan mengekstrak semua file `.jpg/.png` secara otomatis.
        * **Hasil:** Gambar berhasil dikumpulkan dan di- *resize* ke resolusi standar `224x224` piksel.
        """)
        
    with st.expander("Tahap 2: Auto-Labeling (Zero-Shot Learning)"):
        st.markdown("""
        * **Proses:** Memanfaatkan model **OpenAI CLIP** untuk memberikan anotasi otomatis pada 2.000 sampel gambar. 
        * **Mekanisme:** Model diberikan dua deskripsi teks panjang (*prompt*) tentang ciri-ciri porsi lengkap dan porsi kurang. Model kemudian mencocokkan gambar dengan probabilitas teks tertinggi.
        * **Hasil:** Dataset terbelah secara otomatis ke dalam folder `Porsi_Lengkap` dan `Porsi_Kurang`.
        """)

    with st.expander("Tahap 3: Splitting & Augmentasi Data"):
        st.markdown("""
        * **Data Splitting:** Membagi dataset menjadi tiga bagian dengan rasio **70% Training**, **20% Validation**, dan **10% Testing**.
        * **Augmentasi:** Pada data latih (*training*), gambar diputar (*rotation*), dibalik (*horizontal flip*), dan di-*zoom* secara acak agar model tidak gampang menghafal dan lebih kebal terhadap variasi posisi foto.
        """)

    with st.expander("Tahap 4: Transfer Learning & Penanganan Imbalance"):
        st.markdown("""
        * **Base Model:** Menggunakan MobileNetV2 yang sudah dilatih dengan jutaan gambar dari ImageNet.
        * **Class Weights Balanced:** Karena jumlah foto porsi lengkap jauh lebih banyak daripada porsi kurang (*imbalance*), kami menyuntikkan `class_weight_dict`. Hal ini memaksa algoritma untuk memberikan "hukuman" lebih besar jika salah menebak kelas minoritas (Porsi Kurang).
        * **Fase 1 (Training Head):** Melatih lapisan klasifikasi buatan kami selama 10 epoch dengan bobot dasar (*base model*) dibekukan.
        """)

    with st.expander("Tahap 5: Fine-Tuning Terarah"):
        st.markdown("""
        * **Proses:** Membuka kunci (*unfreeze*) sebagian *layer* teratas pada MobileNetV2.
        * **Optimasi:** Melatih ulang model selama 5 epoch tambahan menggunakan *learning rate* yang sangat kecil (`1e-5`). Tujuannya agar bobot dasar tidak hancur, namun bisa beradaptasi spesifik dengan tekstur nasi, sayur, dan lauk.
        * **Hasil Akhir:** Model terbaik secara otomatis disimpan ke dalam format `.h5` yang sekarang berjalan di balik aplikasi ini.
        """)
    
    st.divider()
    
    st.subheader("3. Bagaimana AI Melihat Porsi Makanan?")
    st.markdown("""
    Berbeda dengan AI pendeteksi objek (seperti YOLO) yang sibuk mencari *"di mana letak telur atau tempe"*, model ini menggunakan pendekatan **Image Classification** makro:
    
    1.  **Pemindaian Tekstur:** Filter konvolusi menyapu keseluruhan gambar seperti kanvas, mencari kumpulan piksel bertekstur nasi, lauk, dan sayuran.
    2.  **Deteksi Area Kosong:** Jika AI mendeteksi terlalu banyak dominasi tekstur polos (dasar styrofoam, meja piring melamin yang tidak tertutup), skor akan otomatis turun drastis.
    3.  **Sensitivitas Kelas Tertentu:** Model telah dilatih menggunakan metode *Class Weights Balanced*, membuatnya 3x lipat lebih sensitif terhadap "Porsi Kurang". Memiliki prinsip: *Lebih baik curiga dan ditinjau ulang, daripada kebobolan membiarkan gizi anak kurang.*
    """)

# ==========================================
# TAB 4: INTERPRETASI MODEL 
# ==========================================
with tab4:
    st.header("📊 Interpretasi Hasil Pelatihan Model")
    
    # Memuat gambar evaluasi
    try:
        img_cm = Image.open("confusion_matrix.png") 
        st.image(img_cm, caption="Hasil Evaluasi Data Testing (Confusion Matrix & Classification Report)", use_container_width=True)
    except FileNotFoundError:
        st.warning("⚠️ File 'confusion_matrix.png' belum dimasukkan ke dalam folder proyek.")
    
    st.divider() 
    
    st.markdown("""
    Berdasarkan pengujian pada **574 data gambar baru** (*unseen testing data*), model ini terbukti memiliki kemampuan generalisasi yang sangat baik dan tidak mengalami *overfitting*. Berikut adalah rincian performanya:
    
    * **Akurasi Keseluruhan (94%):** Model berhasil mengklasifikasikan 539 dari 574 gambar dengan benar (berdasarkan tebakan *True Positive* dan *True Negative*). Hal ini membuktikan bahwa arsitektur AI yang dirancang sudah sangat akurat mengenali pola visual porsi makanan.
    * **Sensitivitas / Recall Tinggi (93%):** Ini adalah metrik paling krusial untuk *Quality Control*. Dari 83 foto yang aslinya porsi kurang, model berhasil mendeteksi **77 foto** dengan tepat (hanya kebobolan 6 foto).
    * **Toleransi Alarm Palsu / Precision (73%):** Terdapat 29 foto porsi lengkap yang dicurigai model sebagai porsi kurang (*False Positive*). Hal ini merupakan efek yang wajar dari penggunaan metode penyeimbangan *Class Weights* saat masa pelatihan.
    
    **Kesimpulan Evaluasi:**
    Secara sistem operasional, model ini sangat sukses menjalankan fungsinya sebagai garda terdepan pengawasan. Arsitektur sengaja dirancang agar sedikit mengorbankan presisi (menjadi lebih sensitif/cerewet) demi mengamankan nilai *Recall* yang sangat tinggi (93%). 
    
    Hal ini sejalan dengan prinsip *Quality Control* MBG: **Jauh lebih baik mencurigai porsi yang sebenarnya lengkap untuk sekadar ditinjau ulang sebentar oleh auditor manusia, daripada sistem kebobolan membiarkan makanan di bawah standar gizi lolos ke tangan anak-anak.**
    """)

# ==========================================
# TAB 5: SARAN PENGEMBANGAN (BARU)
# ==========================================
with tab5:
    st.header("🚀 Saran Pengembangan (Future Work)")
    st.markdown("""
    Meskipun model ini sudah menunjukkan performa yang solid, terdapat beberapa ruang pengembangan untuk implementasi yang lebih masif di masa depan:
    
    1. **Transisi ke Object Detection (YOLOv8/v9):** Ke depannya, sistem dapat ditingkatkan dari sekadar klasifikasi gambar menjadi deteksi objek. Ini memungkinkan AI untuk menghitung jumlah item secara spesifik (misal: mendeteksi 1 potong ayam, 1 porsi nasi, 1 kotak susu) dan memastikan kelengkapan komponen empat sehat lima sempurna.
    2. **Deployment ke Ekosistem Mobile (TFLite):**
       Model MobileNetV2 dapat dikonversi menjadi format TensorFlow Lite. Ini memungkinkan model ditanamkan langsung ke dalam aplikasi Android/iOS kurir pengantar makanan, sehingga deteksi bisa dilakukan secara *offline* melalui kamera *smartphone*.
    3. **Penambahan Variasi Dataset:**
       Memperkaya dataset *training* dengan variasi pencahayaan yang lebih ekstrem (gelap/terlalu terang) dan berbagai jenis wadah makan siang lokal di seluruh provinsi untuk meningkatkan ketahanan (*robustness*) model.
    """)


# ==========================================
# TAB 6: TENTANG KAMI
# ==========================================
with tab6:
    st.header("👥 Profil Kelompok")
    st.markdown("""
    Kelompok kami terdiri dari 5 mahasiswa Teknik Informatika.

    **Anggota Kelompok:**
    * 👤 **Fadli Haidar Nugraha | 1237050077**
    * 👤 **Fawwaz Fadel Rahman | 1237050038**
    * 👤 **Fariz Ahmad Fadillah |  1237050064**
    * 👤 **Fardho Zurrachman | 1237050148**
    * 👤 **Fauzan Ramdhani | 1237050045**
    
    
    *Universitas Islam Negeri Sunan Gunung Djati Bandung | Teknik Informatika*
    """)
    
    st.info("Terima kasih telah mencoba aplikasi deteksi porsi makanan cerdas kami!")