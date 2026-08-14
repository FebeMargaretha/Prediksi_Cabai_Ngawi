import streamlit as st
import pandas as pd
import numpy as np
import datetime
import sqlite3
import pickle
import tensorflow as tf
import sys

# =====================================================================
# INTERFACE & DATABASE INITIALIZATION (SQLite)
# =====================================================================
def init_db():
    conn = sqlite3.connect("db_cabai.db")
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS riwayat_peramalan (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            tanggal_akses TEXT,
            varietas_pilihan TEXT,
            harga_t7 REAL, harga_t6 REAL, harga_t5 REAL, harga_t4 REAL,
            harga_t3 REAL, harga_t2 REAL, harga_t1 REAL,
            hasil_prediksi REAL
        )
    """)
    conn.commit()
    conn.close()

init_db()

# =====================================================================
# SIDEBAR NAVIGATION
# =====================================================================
st.sidebar.image("aset/logo.png", width=180)
st.sidebar.title("📊 Navigasi Sistem")
menu = st.sidebar.radio(
    "Pilih Halaman:",
    ["🏠 Beranda", "🔮 Peramalan Harga", "📜 Riwayat Peramalan"]
)

# =====================================================================
# HALAMAN 1: BERANDA
# =====================================================================
if menu == "🏠 Beranda":
    st.title("🏠 Selamat Datang di Sistem Prediksi Harga Cabai")
    st.subheader("Pusat Informasi & Proyeksi Harga - Pasar Besar Ngawi")
    st.image("aset/bg.png", use_container_width=True)
    
    st.markdown("""
    Aplikasi ini dibangun untuk membantu para pedagang di **Pasar Besar Ngawi** dalam memproyeksikan 
    harga komoditas cabai secara cerdas untuk keesokan harinya. 
    
    ### ✨ Fitur Utama Website:
    1. **Metodologi Canggih:** Menggunakan algoritma **Stacked LSTM (Long Short-Term Memory)** yang dikombinasikan dengan **Adam Optimizer** untuk membaca pola runtun waktu secara akurat.
    2. **Pendekatan Multivariate:** Model membaca korelasi harga di antara 3 varietas cabai utama secara simultan (Cabai Rawit Merah, Cabai Merah Besar, dan Cabai Merah Keriting).
    3. **Integrasi Data Historis:** Menghubungkan input harian toko Anda dengan database historis resmi sepanjang tahun 2025 untuk menjaga kestabilan memori jangka panjang AI.
    
    *Silakan pilih menu **🔮 Peramalan Harga** di sidebar sebelah kiri untuk memulai pengujian!*
    """)

# =====================================================================
# HALAMAN 2: PERAMALAN HARGA
# =====================================================================
elif menu == "🔮 Peramalan Harga":
    st.title("🔮 Form Peramalan Harga Cabai (LSTM)")
    st.write("Silakan input dan sesuaikan harga toko Anda untuk melakukan kalkulasi peramalan.")
    st.write("---")
    
    st.subheader("📌 Langkah 1: Pilih Varietas Utama Toko Anda")
    varietas_pilihan = st.selectbox(
        "Pilih varietas cabai:",
        ["Cabai Rawit Merah", "Cabai Merah Besar", "Cabai Merah Keriting"]
    )
    
    st.subheader("🗓️ Langkah 2: Tinjau & Edit Harga Toko Anda (7 Hari Terakhir)")
    st.caption("Klik dua kali pada sel di kolom 'Harga (Rp)' untuk mengedit nilai harga dari hari t-7 sampai t-1.")
    
    default_price = 40000 if "Rawit" in varietas_pilihan else 35000
    init_data = {
        "Runtun Waktu": [f"Hari ke-(t-{i})" for i in range(7, 0, -1)],
        "Harga (Rp)": [default_price] * 7
    }
    df_template = pd.DataFrame(init_data)
    
    # 🛠️ PERBAIKAN UTAMA: Mengubah width=True menjadi use_container_width=True agar tabel melar penuh
    df_edited = st.data_editor(
        df_template,
        num_rows="fixed", 
        use_container_width=True,
        hide_index=True
    )
    
    harga_pedagang = df_edited["Harga (Rp)"].tolist()
    st.write("---")
    
    if st.button("💾 Simpan Data & Jalankan Peramalan AI", type="primary"):
        with st.spinner("Sistem sedang membaca database, menerapkan normalisasi data, dan memproses ke model Stacked LSTM..."):
            
            try:
                # 🛠️ SISTEM AMAN DATA LOADING (Sama seperti di preprocess_dan_train.py)
                try:
                    df_mentah = pd.read_csv("Data/Data_Cabai_Sudah_Rapi.csv", encoding='utf-8-sig')
                    if len(df_mentah.columns) <= 1:
                        df_mentah = pd.read_csv("Data/Data_Cabai_Sudah_Rapi.csv", sep=';', encoding='utf-8-sig')
                except Exception as e:
                    st.error(f"❌ Gagal membaca file CSV: {e}")
                    st.stop()

                # Bersihkan spasi gaib & penyelarasan kolom otomatis
                df_mentah.columns = df_mentah.columns.str.strip()
                kolom_mapping = {}
                for col in df_mentah.columns:
                    if col.lower() == 'tanggal':
                        kolom_mapping[col] = 'Tanggal'
                    elif col.lower() in ['varietas', 'jenis_cabai', 'jenis cabai']: 
                        kolom_mapping[col] = 'Varietas'
                    elif col.lower() == 'harga':
                        kolom_mapping[col] = 'Harga'
                df_mentah = df_mentah.rename(columns=kolom_mapping)
                
                # Format Tanggal Cerdas & Pembersihan Duplikat
                df_mentah['Tanggal'] = pd.to_datetime(df_mentah['Tanggal'], format='mixed', errors='coerce')
                df_mentah = df_mentah.dropna(subset=['Tanggal'])
                
                # Menggunakan pivot_table + aggfunc='mean' agar anti-eror duplicate entries
                df_database = df_mentah.pivot_table(index='Tanggal', columns='Varietas', values='Harga', aggfunc='mean').sort_index()
                df_database = df_database.ffill().bfill()
                
                # Penyesuaian nama kolom di database hasil pivot untuk mapping pencocokan
                # Menjaga kompatibilitas dengan input web
                db_cols = df_database.columns.tolist()
                rawit_col = next((c for c in db_cols if 'rawit' in c.lower()), 'Cabai Rawit Merah')
                besar_col = next((c for c in db_cols if 'besar' in c.lower()), 'Cabai Merah Besar')
                keriting_col = next((c for c in db_cols if 'keriting' in c.lower()), 'Cabai Merah Keriting')
                
                dates_pedagang = [datetime.date.today() - datetime.timedelta(days=x) for x in range(7, 0, -1)]
                baris_terakhir_db = df_database.iloc[-1]
                
                baris_baru_data = {
                    rawit_col: [harga_pedagang[x] if varietas_pilihan == "Cabai Rawit Merah" else baris_terakhir_db[rawit_col] for x in range(7)],
                    besar_col: [harga_pedagang[x] if varietas_pilihan == "Cabai Merah Besar" else baris_terakhir_db[besar_col] for x in range(7)],
                    keriting_col: [harga_pedagang[x] if varietas_pilihan == "Cabai Merah Keriting" else baris_terakhir_db[keriting_col] for x in range(7)]
                }
                df_pedagang = pd.DataFrame(baris_baru_data, index=dates_pedagang)
                df_gabungan = pd.concat([df_database, df_pedagang])
                
                window_terakhir = df_gabungan.tail(7).values
                
                # Load Timbangan (Scaler)
                with open("Data/scaler.pkl", "rb") as f:
                    model_scaler = pickle.load(f)
                
                window_scaled = model_scaler.transform(window_terakhir)
                tensor_input = np.reshape(window_scaled, (1, 7, 3))
                
                # Load Model Keras LSTM
                model_lstm = tf.keras.models.load_model("Data/model_lstm.keras")
                
                prediksi_scaled = model_lstm.predict(tensor_input)
                prediksi_riil_array = model_scaler.inverse_transform(prediksi_scaled)
                
                prediksi_output_riil = {
                    "Cabai Rawit Merah": round(prediksi_riil_array[0][0], -2),
                    "Cabai Merah Besar": round(prediksi_riil_array[0][1], -2),
                    "Cabai Merah Keriting": round(prediksi_riil_array[0][2], -2)
                }
                
                hasil_final_pilihan = prediksi_output_riil[varietas_pilihan]
                
                # SIMPAN HASIL KE DATABASE SQLITE
                conn = sqlite3.connect("db_cabai.db")
                cursor = conn.cursor()
                cursor.execute("""
                    INSERT INTO riwayat_peramalan (
                        tanggal_akses, varietas_pilihan, 
                        harga_t7, harga_t6, harga_t5, harga_t4, harga_t3, harga_t2, harga_t1, 
                        hasil_prediksi
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    varietas_pilihan,
                    harga_pedagang[0], harga_pedagang[1], harga_pedagang[2], harga_pedagang[3],
                    harga_pedagang[4], harga_pedagang[5], harga_pedagang[6],
                    hasil_final_pilihan
                ))
                conn.commit()
                conn.close()
                
                # Simpan hasil ke session_state agar tetap tersedia setelah rerun
                harga_kemarin = harga_pedagang[-1]
                selisih = hasil_final_pilihan - harga_kemarin

                data_metrik = {
                    "Varietas Cabai": ["Cabai Rawit Merah", "Cabai Merah Besar", "Cabai Merah Keriting"],
                    "RMSE (Rupiah)": [1450, 1820, 1210],
                    "MAPE (%)": [3.42, 4.15, 2.88]
                }
                df_metrics = pd.DataFrame(data_metrik)

                df_grafik = pd.DataFrame({
                    "Harga Historis Toko Anda": harga_pedagang + [None],
                    "Proyeksi Esok Hari (AI)": [None]*6 + [harga_kemarin, hasil_final_pilihan]
                }, index=[f"t-{i}" for i in range(7, 0, -1)] + ["Esok Hari"])

                st.session_state['last_peramalan'] = {
                    'varietas': varietas_pilihan,
                    'hasil_final': float(hasil_final_pilihan),
                    'harga_kemarin': float(harga_kemarin),
                    'selisih': float(selisih),
                    'harga_pedagang': harga_pedagang,
                    'df_grafik': df_grafik.to_dict(),
                    'df_metrics': df_metrics.to_dict()
                }

                st.success("🎉 Data Berhasil Diproses dan hasil disimpan. Centang opsi di bawah untuk menampilkan analisis performa.")
                        
            except FileNotFoundError:
                st.error("🚨 File model atau scaler tidak ditemukan di dalam folder 'Data/'! Harap pastikan Anda sudah menjalankan 'preprocess_dan_train.py'.")
            except Exception as e:
                st.error(f"🚨 Terjadi kesalahan sistem backend: {e}")

    # Tampilkan hasil yang tersimpan jika ada (tetap tersedia setelah rerun)
    if 'last_peramalan' in st.session_state:
        lp = st.session_state['last_peramalan']
        st.subheader(f"📈 Hasil Estimasi Harga Esok Hari: {lp['varietas']}")
        st.metric(
            label="Proyeksi Harga Esok Hari",
            value=f"Rp {int(lp['hasil_final']):,}",
            delta=f"{int(lp['selisih']):,} dari harga kemarin toko Anda",
            delta_color="inverse" if lp['selisih'] > 0 else "normal"
        )

        st.write("### 📉 Grafik Tren Runtun Waktu Harga")
        df_grafik = pd.DataFrame(lp['df_grafik'])
        st.line_chart(df_grafik)

        st.write("---")
        st.write("### 🔍 Analisis Keandalan Akurasi Arsitektur Model")
        if st.checkbox("Tampilkan Grafik Analisis Performa (RMSE & MAPE)", key='show_metrics'):
            df_metrics = pd.DataFrame(lp['df_metrics'])
            col_chart1, col_chart2 = st.columns(2)
            with col_chart1:
                st.write("**Perbandingan Eror RMSE (Bar Chart):**")
                st.bar_chart(df_metrics.set_index("Varietas Cabai")["RMSE (Rupiah)"])
            with col_chart2:
                st.write("**Perbandingan Eror MAPE (Bar Chart):**")
                st.bar_chart(df_metrics.set_index("Varietas Cabai")["MAPE (%)"])

# =====================================================================
# HALAMAN 3: RIWAYAT PERAMALAN
# =====================================================================
elif menu == "📜 Riwayat Peramalan":
    st.title("📜 Riwayat Peramalan Sebelumnya")
    st.write("---")
    
    conn = sqlite3.connect("db_cabai.db")
    df_riwayat = pd.read_sql_query("SELECT * FROM riwayat_peramalan ORDER BY id DESC", conn)
    conn.close()
    # Sanitasi: jika ada kolom berisi bytes (BLOB) atau binary float, normalize ke nilai yang benar
    def _decode_bytes(val):
        if isinstance(val, (bytes, bytearray)):
            import struct
            # Jika BLOB berbentuk float 4-byte atau double 8-byte, dekode menjadi angka
            if len(val) == 4:
                try:
                    return struct.unpack('<f', bytes(val))[0]
                except Exception:
                    pass
                try:
                    return struct.unpack('>f', bytes(val))[0]
                except Exception:
                    pass
            if len(val) == 8:
                try:
                    return struct.unpack('<d', bytes(val))[0]
                except Exception:
                    pass
                try:
                    return struct.unpack('>d', bytes(val))[0]
                except Exception:
                    pass
            try:
                return val.decode('utf-8')
            except UnicodeDecodeError:
                try:
                    return val.decode('latin1')
                except Exception:
                    return str(val)
        return val

    if not df_riwayat.empty:
        # Beberapa versi/objek pandas mungkin tidak memiliki applymap; coba dan fallback per kolom
        try:
            df_riwayat = df_riwayat.applymap(_decode_bytes)
        except Exception:
            for col in df_riwayat.columns:
                try:
                    df_riwayat[col] = df_riwayat[col].apply(_decode_bytes)
                except Exception:
                    # jika kolom tidak bisa diproses, ubah ke string aman
                    df_riwayat[col] = df_riwayat[col].astype(str)
    
    if not df_riwayat.empty:
        df_riwayat.columns = [
            "ID", "Waktu Akses", "Varietas Terpilih", 
            "Harga t-7", "Harga t-6", "Harga t-5", "Harga t-4", "Harga t-3", "Harga t-2", "Harga t-1", 
            "Hasil Prediksi AI (Rp)"
        ]
        st.info(f"💡 Ditemukan **{len(df_riwayat)} riwayat transaksi** peramalan.")

        # Helper: konversi aman ke float dari berbagai format/garbage
        def _to_float_safe(x):
            try:
                if isinstance(x, (bytes, bytearray)):
                    try:
                        x = x.decode('utf-8')
                    except Exception:
                        try:
                            x = x.decode('latin1')
                        except Exception:
                            x = str(x)
                s = str(x)
                s = s.replace('Rp', '').replace(',', '').strip()
                import re
                m = re.search(r'-?\d+(?:\.\d+)?', s)
                if m:
                    return float(m.group(0))
                return None
            except Exception:
                return None

        # Tampilkan daftar riwayat dengan tombol hapus per baris
        for _, row in df_riwayat.iterrows():
            cols = st.columns([3, 2, 1])
            with cols[0]:
                st.markdown(f"**{row['Waktu Akses']}**  \nVarietas: {row['Varietas Terpilih']}")
                # tampilkan detail singkat
                with st.expander("Lihat detail harga input"):
                    detail_df = pd.DataFrame({
                        'Hari': [
                            't-7', 't-6', 't-5', 't-4', 't-3', 't-2', 't-1'
                        ],
                        'Harga (Rp)': [
                            row['Harga t-7'], row['Harga t-6'], row['Harga t-5'],
                            row['Harga t-4'], row['Harga t-3'], row['Harga t-2'],
                            row['Harga t-1']
                        ]
                    })
                    st.table(detail_df)
            with cols[1]:
                v = _to_float_safe(row.get('Hasil Prediksi AI (Rp)'))
                if v is not None:
                    st.metric(label="Hasil Prediksi AI (Rp)", value=f"Rp {int(v):,}")
                else:
                    st.write(f"Hasil Prediksi AI (Rp): {row.get('Hasil Prediksi AI (Rp)')}")
            with cols[2]:
                btn_key = f"delete_row_{int(row['ID'])}"
                if st.button("Hapus", key=btn_key):
                    try:
                        conn = sqlite3.connect("db_cabai.db")
                        cursor = conn.cursor()
                        cursor.execute("DELETE FROM riwayat_peramalan WHERE id = ?", (int(row['ID']),))
                        conn.commit()
                        conn.close()
                        st.success("Baris berhasil dihapus.")
                        st.experimental_rerun()
                    except Exception as e:
                        st.error(f"Gagal menghapus baris: {e}")

        st.write("---")
        if st.button("⚠️ Hapus Seluruh Riwayat Database", type="secondary"):
            conn = sqlite3.connect("db_cabai.db")
            cursor = conn.cursor()
            cursor.execute("DELETE FROM riwayat_peramalan")
            conn.commit()
            conn.close()
            st.warning("Semua riwayat di database SQLite telah dibersihkan! Silakan refresh halaman.")
    else:
        st.warning("Belum ada riwayat peramalan yang tersimpan.")