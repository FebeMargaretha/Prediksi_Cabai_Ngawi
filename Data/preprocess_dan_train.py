import pandas as pd
import numpy as np
import pickle
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
from sklearn.preprocessing import MinMaxScaler
import sys

print("======= 🛠️ PROSES PREPROCESSING & TRAINING LSTM (50 EPOCH) =======")

# =========================================================================
# 1. BACA DATASET SECARA AMAN (Auto-detect separator, BOM encoding, & Spasi)
# =========================================================================
try:
    # Mencoba baca pakai koma (,) default dan antisipasi file simpanan Excel (utf-8-sig)
    df_mentah = pd.read_csv("Data_Cabai_Sudah_Rapi.csv", encoding='utf-8-sig')
    
    # Jika salah baca separator (efeknya data numpuk jadi 1 kolom), switch ke titik koma (;)
    if len(df_mentah.columns) <= 1:
        df_mentah = pd.read_csv("Data_Cabai_Sudah_Rapi.csv", sep=';', encoding='utf-8-sig')
except Exception as e:
    print(f"❌ Gagal membaca file CSV: {e}")
    sys.exit()

# Bersihkan spasi gaib di ujung nama kolom (misal: 'Tanggal ' -> 'Tanggal')
df_mentah.columns = df_mentah.columns.str.strip()

# Deteksi kolom secara otomatis tanpa peduli huruf besar/kecil atau variasi nama kolom
kolom_mapping = {}
for col in df_mentah.columns:
    if col.lower() == 'tanggal':
        kolom_mapping[col] = 'Tanggal'
    elif col.lower() in ['varietas', 'jenis_cabai', 'jenis cabai']: 
        kolom_mapping[col] = 'Varietas'
    elif col.lower() == 'harga':
        kolom_mapping[col] = 'Harga'

# Terapkan nama kolom standar baru
df_mentah = df_mentah.rename(columns=kolom_mapping)

# Validasi akhir untuk memastikan 3 kolom utama wajib ada
fitur_wajib = ['Tanggal', 'Varietas', 'Harga']
if not all(x in df_mentah.columns for x in fitur_wajib):
    print(f"❌ Eror: Struktur kolom CSV tidak sesuai standar!")
    print(f"Kolom yang berhasil dibaca sistem: {df_mentah.columns.tolist()}")
    sys.exit()

# Simpan sampel string tanggal asli sebelum diconvert (untuk debugging jika gagal)
sampel_tanggal_asli = df_mentah['Tanggal'].dropna().head(3).tolist()

# Mengubah kolom Tanggal menjadi format datetime secara otomatis (Fitur Cerdas 'mixed')
df_mentah['Tanggal'] = pd.to_datetime(df_mentah['Tanggal'], format='mixed', errors='coerce')

# Hapus data yang tanggalnya gagal diconvert
df_mentah = df_mentah.dropna(subset=['Tanggal'])

# PIVOT TABLE AMAN: Menggunakan pivot_table + aggfunc='mean' untuk meratakan data duplikat
df_database = df_mentah.pivot_table(index='Tanggal', columns='Varietas', values='Harga', aggfunc='mean').sort_index()

# Antisipasi jika ada tanggal bolong yang bikin nilai kosong (NaN) setelah di-pivot
df_database = df_database.ffill().bfill()

total_hari = len(df_database)

# Peringatan darurat kalau data hasil filter ternyata kosong
if total_hari == 0:
    print("\n❌ EROR KRITIS: Format Tanggal di CSV benar-benar tidak dikenali oleh Python!")
    print(f"Bentuk teks asli tanggal di file CSV lu seperti ini: {sampel_tanggal_asli}")
    print("Silakan cek kembali file CSV lu.")
    sys.exit()

print(f"✔️ Dataset berhasil dibersihkan dan dimuat!")
print(f"Total durasi data historis setelah pembersihan: {total_hari} hari.")

# =========================================================================
# 2. CHRONOLOGICAL SPLITTING (80% Train : 20% Test)
# =========================================================================
n_train = int(total_hari * 0.8) 
df_train = df_database.iloc[:n_train]
df_test = df_database.iloc[n_train:]

print(f"✔️ Data Latih (80%): {len(df_train)} hari")
print(f"✔️ Data Uji (20%): {len(df_test)} hari")

# =========================================================================
# 3. MINMAX SCALING
# =========================================================================
scaler = MinMaxScaler(feature_range=(0, 1))
train_scaled = scaler.fit_transform(df_train)
test_scaled = scaler.transform(df_test)

with open("scaler.pkl", "wb") as f:
    pickle.dump(scaler, f)
print("✔️ Objek Timbangan (scaler.pkl) berhasil disimpan!")

# =========================================================================
# 4. PEMBENTUKAN SLIDING WINDOW (Timestep = 7)
# =========================================================================
def create_sliding_windows(data, timestep=7):
    X, y = [], []
    for i in range(len(data) - timestep):
        X.append(data[i : i + timestep, :]) 
        y.append(data[i + timestep, :])     
    return np.array(X), np.array(y)

X_train, y_train = create_sliding_windows(train_scaled, timestep=7)
X_test, y_test = create_sliding_windows(test_scaled, timestep=7)

# =========================================================================
# 5. MEMBANGUN ARSITEKTUR STACKED LSTM + ADAM OPTIMIZER
# =========================================================================
model = Sequential([
    LSTM(50, return_sequences=True, input_shape=(7, 3)), 
    LSTM(50, return_sequences=False),                    
    Dense(25, activation='relu'),
    Dense(3)                                             
])

model.compile(optimizer='adam', loss='mean_squared_error')

print("\n🚀 Memulai Proses Training Model LSTM selama 50 Epoch...")
model.fit(X_train, y_train, epochs=50, batch_size=16, verbose=1)
print("✔️ Training Selesai!")

# =========================================================================
# 6. SIMPAN MODEL HASIL TRAINING
# =========================================================================
model.save("model_lstm.keras")
print("✔️ Model Stacked LSTM Asli (model_lstm.keras) berhasil disimpan!")
print("=================================================================")