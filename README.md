# 🍱 Sistem Cerdas Deteksi Porsi MBG

Sistem cerdas berbasis Artificial Intelligence (AI) untuk melakukan otomatisasi **Quality Control (QC)** pada program nasional **Makan Bergizi Gratis (MBG)**. Aplikasi ini mendeteksi kelengkapan porsi makanan di dalam kotak makan siang secara otomatis menggunakan metode klasifikasi gambar makro berbasis Deep Learning.

Aplikasi ini dikembangkan sebagai bagian dari Tugas Akhir mata kuliah *Machine Learning*.

---

## 📸 Tampilan Aplikasi
Aplikasi berbasis web ini dibuat menggunakan **Streamlit** dan memiliki 6 tab navigasi:
1. **Evaluasi Foto**: Modul utama untuk mengunggah foto kotak makan siang dan mendeteksi porsi makanan secara instan.
2. **Latar Belakang**: Latar belakang masalah mengenai pentingnya QC otomatis dalam program MBG.
3. **Algoritma**: Detail model AI yang digunakan dan alur pipeline pembuatan proyek (*Auto-Labeling* -> *Augmentasi* -> *Fine-Tuning*).
4. **Interpretasi Model**: Analisis performa model menggunakan Confusion Matrix dan Classification Report dengan fokus pada nilai *Recall* tinggi (93%).
5. **Saran Pengembangan**: Rencana pengembangan proyek ke depan (seperti Object Detection YOLO dan TFLite).
6. **Tentang Kami**: Profil pengembang kelompok.

---

## 🧠 Dapur Pacu & Algoritma
Sistem ini menggunakan pendekatan **Hybrid AI** untuk efisiensi labeling dan akurasi tinggi:
* **OpenAI CLIP (Zero-Shot Learning)**: Digunakan untuk memberikan anotasi/label otomatis pada dataset mentah (2.000+ gambar) menjadi kelas `Porsi_Lengkap` dan `Porsi_Kurang` tanpa perlu labeling manual satu per satu.
* **MobileNetV2 (Transfer Learning & Fine-Tuning)**: Model Convolutional Neural Network (CNN) ringan yang di-*fine-tuning* secara terarah dengan ketahanan akurasi pengujian mencapai **94%** dan sensitivitas (*Recall*) deteksi kelas Porsi Kurang sebesar **93%**.
* **Class Weights Balanced**: Menyeimbangkan representasi data latih minoritas agar model lebih peka mendeteksi kotak makan dengan porsi yang kurang.

---

## 📁 Struktur Direktori
```text
mbg-portion-detector/
│
├── Model_MBG_FineTuned_Terbaik.h5   # File model Keras/TensorFlow hasil fine-tuning
├── app.py                            # Kode utama aplikasi web Streamlit
├── requirements.txt                  # Daftar modul/dependencies Python
├── confusion_matrix.png              # Grafik hasil evaluasi model
├── .gitignore                        # Konfigurasi pengabaian file Git
└── README.md                         # Dokumentasi proyek (file ini)
```

---

## 🚀 Cara Menjalankan Aplikasi Secara Lokal

### 1. Prasyarat
Pastikan Anda sudah menginstal Python (disarankan versi 3.11).

### 2. Kloning Repositori
```bash
git clone https://github.com/USERNAME/mbg-portion-detector.git
cd mbg-portion-detector
```

### 3. Instalasi Dependensi
Instal pustaka-pustaka yang diperlukan menggunakan `pip`:
```bash
pip install -r requirements.txt
```

### 4. Jalankan Aplikasi
Jalankan server Streamlit lokal:
```bash
python -m streamlit run app.py
```
Aplikasi secara otomatis akan terbuka di browser Anda pada alamat `http://localhost:8501`.

---

## 👥 Profil Pengembang (Kelompok 5)
* 👤 **Fadli Haidar Nugraha** | 1237050077
* 👤 **Fawwaz Fadel Rahman** | 1237050038
* 👤 **Fariz Ahmad Fadillah** | 1237050064
* 👤 **Fardho Zurrachman** | 1237050148
* 👤 **Fauzan Ramdhani** | 1237050045

*Teknik Informatika | Universitas Islam Negeri Sunan Gunung Djati Bandung*
