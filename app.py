import streamlit as st
import pandas as pd
import numpy as np
import tensorflow as tf
import joblib

st.set_page_config(
    page_title="Sistem Deteksi Stunting Balita",
    layout="wide"
)

#load model and preprocessing artifacts
@st.cache_resource
def load_artifacts():
    model = tf.keras.models.load_model("models/mlp_stunting_final.keras")
    prep = joblib.load("data/preprocessed_stunting_data.joblib")
    
    scaler = prep["scaler"]
    gender_encoder = prep["gender_encoder"]
    target_encoder = prep["target_encoder"]
    feature_cols = list(prep["X_train"].columns)
    
    return model, scaler, gender_encoder, target_encoder, feature_cols

model, scaler, gender_encoder, target_encoder, feature_cols = load_artifacts()
CLASS_NAMES = list(target_encoder.classes_)
NUM_COLS = ["Umur (bulan)", "Tinggi Badan (cm)"]

#data preprocessing for raw input 
def predict_stunting(df_raw):
    df_proc = df_raw.copy()
    
    df_proc["Jenis Kelamin"] = df_proc["Jenis Kelamin"].astype(str).str.strip().str.lower()
    df_proc["Jenis Kelamin"] = gender_encoder.transform(df_proc["Jenis Kelamin"])
    df_proc[NUM_COLS] = scaler.transform(df_proc[NUM_COLS])
    
    X_input = df_proc[feature_cols].values.astype(np.float32)
    
    probs = model.predict(X_input, verbose=0)
    pred_indices = np.argmax(probs, axis=1)
    
    hasil_label = target_encoder.inverse_transform(pred_indices)
    confidence = np.max(probs, axis=1) * 100
    
    return hasil_label, confidence, probs

st.title("🩺 Aplikasi Skrining Status Gizi & Stunting Balita")
tab1, tab2 = st.tabs(["👶 Pemeriksaan Individu (Kader/Bidan)", "📋 Skrining Massal (Upload CSV Posyandu)"])

# Tab 1: Individual Screening
with tab1:
    st.subheader("Input Data Balita")
    
    st.write("**Isi Cepat Contoh Kasus Uji:**")
    col_p1, col_p2, col_p3 = st.columns(3)
    if col_p1.button("Contoh 1: Balita Normal", use_container_width=True):
        st.session_state.update({"umur": 24, "jk": "Laki-laki", "tinggi": 87.5})
    if col_p2.button("Contoh 2: Indikasi Stunted", use_container_width=True):
        st.session_state.update({"umur": 24, "jk": "Perempuan", "tinggi": 78.0})
    if col_p3.button("Contoh 3: Severely Stunted", use_container_width=True):
        st.session_state.update({"umur": 30, "jk": "Laki-laki", "tinggi": 76.5})

    with st.form("form_individu"):
        c1, c2, c3, c4 = st.columns([2, 1, 1, 1])
        nama_balita = c1.text_input("Nama Balita (Opsional)", placeholder="Contoh: Budi Santoso")
        umur = c2.number_input("Umur (Bulan)", min_value=0, max_value=60, value=st.session_state.get("umur", 24))
        jk = c3.selectbox(
            "Jenis Kelamin",
            ["Laki-laki", "Perempuan"],
            index=0 if st.session_state.get("jk", "Laki-laki") == "Laki-laki" else 1
        )
        tinggi = c4.number_input(
            "Tinggi Badan (cm)",
            min_value=30.0,
            max_value=130.0,
            value=st.session_state.get("tinggi", 85.0),
            step=0.1
        )
        
        submitted = st.form_submit_button("🔍 Analisis Status Gizi", type="primary", use_container_width=True)

    if submitted:
        input_df = pd.DataFrame([{
            "Umur (bulan)": umur,
            "Jenis Kelamin": jk,
            "Tinggi Badan (cm)": tinggi
        }])
        
        labels, confs, probs = predict_stunting(input_df)
        status = labels[0]
        conf = confs[0]
        
        st.divider()
        res_col1, res_col2 = st.columns([1.2, 1])
        
        with res_col1:
            nama_tampil = nama_balita if nama_balita.strip() else "Balita"
            st.markdown(f"### Hasil Pemeriksaan: {nama_tampil}")
            st.write(f"**Data Antropometri:** {jk}, Usia **{umur} bulan**, Tinggi **{tinggi} cm**")
            
            if status == "severely stunted":
                st.error(f"🚨 **STATUS: SEVERELY STUNTED (Sangat Pendek)** — Keyakinan Model: **{conf:.2f}%**")
                st.info("**Tindak Lanjut:** Segera rujuk ke Puskesmas/Dokter Spesialis Anak untuk tata laksana gizi buruk/stunting berat.")
            elif status == "stunted":
                st.warning(f"⚠️ **STATUS: STUNTED (Pendek)** — Keyakinan Model: **{conf:.2f}%**")
                st.info("**Tindak Lanjut:** Jadwalkan pemantauan pertumbuhan intensif, pemberian makanan tambahan (PMT) tinggi protein hewani, dan edukasi pola asuh.")
            elif status == "normal":
                st.success(f"✅ **STATUS: NORMAL** — Keyakinan Model: **{conf:.2f}%**")
                st.info("**Tindak Lanjut:** Pertahankan asupan gizi seimbang dan rutin timbang/ukur tiap bulan di Posyandu.")
            else:
                st.info(f"ℹ️ **STATUS: TINGGI** — Keyakinan Model: **{conf:.2f}%**")
                st.write("Pertumbuhan tinggi badan berada di atas rata-rata standar usia.")

        with res_col2:
            st.markdown("**Distribusi Probabilitas Tiap Kelas**")
            prob_df = pd.DataFrame({
                "Status": [c.title() for c in CLASS_NAMES],
                "Probabilitas (%)": np.round(probs[0] * 100, 2)
            }).set_index("Status")
            st.bar_chart(prob_df)

# Tab 2: Mass Screening via CSV Upload
with tab2:
    st.subheader("Upload Data Pengukuran Posyandu (.csv)")
    st.write("Format kolom wajib: `Umur (bulan)`, `Jenis Kelamin` (`Laki-laki` / `Perempuan`), `Tinggi Badan (cm)`.")
    
    sample_csv = pd.DataFrame({
        "Nama Balita": ["Aisyah", "Dimas", "Raka", "Siti"],
        "Umur (bulan)": [12, 24, 36, 18],
        "Jenis Kelamin": ["Perempuan", "Laki-laki", "Laki-laki", "Perempuan"],
        "Tinggi Badan (cm)": [74.0, 77.5, 96.0, 68.0]
    }).to_csv(index=False).encode("utf-8")
    
    st.download_button(
        "📥 Download Contoh Template CSV",
        data=sample_csv,
        file_name="template_data_posyandu.csv",
        mime="text/csv"
    )

    uploaded_file = st.file_uploader("Pilih file CSV data balita", type=["csv"])
    
    if uploaded_file is not None:
        df_upload = pd.read_csv(uploaded_file, sep=None, engine="python")
        df_upload.columns = df_upload.columns.str.strip()
        required_cols = {"Umur (bulan)", "Jenis Kelamin", "Tinggi Badan (cm)"}
        
        if not required_cols.issubset(df_upload.columns):
            st.error(f"Kolom tidak sesuai! Pastikan file memiliki kolom: {', '.join(required_cols)}")
        elif df_upload[list(required_cols)].isna().any().any():
            st.error("Terdapat sel kosong (NaN) pada kolom wajib. Lengkapi atau hapus baris kosong terlebih dahulu.")
        else:
            try:
                labels, confs, _ = predict_stunting(df_upload)
                df_upload["Hasil_Prediksi"] = labels
                df_upload["Confidence (%)"] = np.round(confs, 2)
                
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Total Balita Diperiksa", len(df_upload))
                m2.metric("Normal / Tinggi", sum(df_upload["Hasil_Prediksi"].isin(["normal", "tinggi"])))
                m3.metric("Stunted", sum(df_upload["Hasil_Prediksi"] == "stunted"))
                m4.metric("Severely Stunted", sum(df_upload["Hasil_Prediksi"] == "severely stunted"))
                
                st.dataframe(df_upload, use_container_width=True)
                
                csv_result = df_upload.to_csv(index=False).encode("utf-8")
                st.download_button(
                    "💾 Download Laporan Hasil Skrining (.csv)",
                    data=csv_result,
                    file_name="hasil_skrining_stunting.csv",
                    mime="text/csv",
                    type="primary"
                )
            except ValueError as e:
                st.error(f"Terdapat nilai tidak valid pada data CSV (pastikan Jenis Kelamin hanya berisi 'Laki-laki' atau 'Perempuan'): {e}")