import streamlit as st
import pandas as pd
import joblib

st.set_page_config(
    page_title="Orange Classifier | ML App",
    page_icon="🍊",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;500;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'Poppins', sans-serif;
    }

    .stApp {
        background: #FFF9F2;
        color: #3D2B20;
    }

    /* SIDEBAR */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #FFF0DC, #FFE2BF);
        border-right: 1px solid #F5D1A8;
    }

    [data-testid="stSidebar"] h2 {
        color: #9C3F0C !important;
        font-weight: 700;
    }

    [data-testid="stSidebar"] p,
    [data-testid="stSidebar"] label,
    [data-testid="stSidebar"] span {
        color: #59351F !important;
    }

    /* TEKS UTAMA */
    .stApp p,
    .stApp li {
        color: #49372B;
    }

    h1, h2, h3, h4, h5 {
        color: #9C3F0C !important;
        font-weight: 700 !important;
    }

    /* HEADER */
    .hero {
        background: linear-gradient(120deg, #FF8C32, #F15A24);
        padding: 35px;
        border-radius: 22px;
        color: white;
        margin-bottom: 25px;
        box-shadow: 0 8px 25px rgba(241,90,36,0.18);
    }

    .hero h1 {
        color: white !important;
        font-size: 34px;
        font-weight: 800;
        margin-bottom: 8px;
    }

    .hero p {
        color: #FFFFFF !important;
        font-size: 15px;
        margin-bottom: 0;
    }

    /* JUDUL SECTION */
    .section-title {
        color: #9C3F0C;
        font-size: 21px;
        font-weight: 700;
        margin-bottom: 15px;
    }

    /* KARTU INFORMASI */
    .info-card {
        background: #FFFFFF;
        padding: 20px;
        border-radius: 16px;
        border: 1px solid #F3DFC9;
        box-shadow: 0 4px 15px rgba(130,75,25,0.05);
        margin-bottom: 12px;
    }

    .info-label {
        color: #67452F !important;
        font-size: 13px;
        font-weight: 600;
    }

    .info-value {
        color: #B9470D !important;
        font-size: 25px;
        font-weight: 700;
        margin-top: 5px;
    }

    /* KARTU HASIL */
    .result-card {
        background: linear-gradient(135deg, #FFF0DD, #FFFFFF);
        border: 2px solid #FFB66D;
        padding: 28px;
        border-radius: 20px;
        text-align: center;
        margin-top: 12px;
    }

    .result-label {
        color: #814019 !important;
        font-size: 14px;
        font-weight: 700;
    }

    .result-value {
        color: #D94E0B !important;
        font-size: 32px;
        font-weight: 800;
        margin: 10px 0;
    }

    .result-icon {
        font-size: 45px;
    }

    /* TOMBOL */
    div.stButton > button {
        background: linear-gradient(90deg, #FF8C32, #F15A24);
        color: #FFFFFF !important;
        border: none;
        border-radius: 12px;
        height: 52px;
        font-weight: 700;
        font-size: 16px;
        transition: 0.3s;
    }

    div.stButton > button:hover {
        background: linear-gradient(90deg, #E96820, #D94816);
        color: #FFFFFF !important;
        border: none;
        box-shadow: 0 5px 15px rgba(241,90,36,0.25);
    }

    /* METRIC */
    div[data-testid="stMetric"] {
        background: #FFFFFF;
        padding: 16px;
        border-radius: 14px;
        border: 1px solid #F3DFC9;
    }

    [data-testid="stMetricLabel"] {
        color: #67452F !important;
        font-weight: 600 !important;
    }

    [data-testid="stMetricValue"] {
        color: #C44F12 !important;
        font-weight: 700 !important;
    }

    /* INPUT */
    .stSlider label,
    .stSelectbox label {
        color: #59351F !important;
        font-weight: 600 !important;
    }

    .stSelectbox div[data-baseweb="select"] {
        color: #3D2B20 !important;
    }

    /* CAPTION */
    [data-testid="stCaptionContainer"] {
        color: #72523D !important;
    }

    /* DATAFRAME */
    [data-testid="stDataFrame"] {
        color: #3D2B20 !important;
    }

    /* FOOTER */
    .footer {
        text-align: center;
        color: #72523D !important;
        font-size: 12px;
        padding: 20px;
    }

    /* PEMISAH */
    hr {
        border-color: #F1DCC6;
    }

    /* PROGRESS BAR */
    .stProgress > div > div > div > div {
        background-color: #F15A24;
    }

    /* EXPANDER */
    [data-testid="stExpander"] {
        background: #FFFFFF;
        border: 1px solid #F3DFC9;
        border-radius: 12px;
    }

    /* RESPONSIVE */
    @media (max-width: 768px) {
        .hero {
            padding: 25px 20px;
        }

        .hero h1 {
            font-size: 25px;
        }

        .info-value {
            font-size: 20px;
        }
    }
</style>
""", unsafe_allow_html=True)


# ==========================================
# LOAD MODEL
# ==========================================
@st.cache_resource
def load_model():
    return joblib.load("model_klasifikasi_jeruk.joblib")

model = load_model()


# ==========================================
# HEADER
# ==========================================
st.markdown("""
<div class="hero">
    <h1>🍊 Orange Quality Classifier</h1>
    <p>
        Sistem klasifikasi kualitas jeruk berbasis Machine Learning.
        Masukkan karakteristik jeruk untuk mendapatkan hasil prediksi.
    </p>
</div>
""", unsafe_allow_html=True)


# ==========================================
# SIDEBAR INPUT
# ==========================================
with st.sidebar:

    st.markdown("## 🍊 Parameter Jeruk")
    st.caption("Sesuaikan karakteristik jeruk di bawah ini.")

    st.divider()

    st.markdown("### 📏 Ukuran & Fisik")

    diameter = st.slider(
        "Diameter (cm)",
        4.0, 10.0, 6.5, 0.1
    )

    berat = st.slider(
        "Berat (gram)",
        100.0, 250.0, 210.0, 1.0
    )

    tebal_kulit = st.slider(
        "Tebal Kulit (cm)",
        0.2, 1.0, 0.8, 0.05
    )

    kadar_gula = st.slider(
        "Kadar Gula (°Brix)",
        8.0, 14.0, 12.0, 0.1
    )

    st.divider()

    st.markdown("### 🌱 Karakteristik Jeruk")

    asal_daerah = st.selectbox(
        "Asal Daerah",
        ["Kalimantan", "Jawa Barat", "Jawa Tengah"]
    )

    warna = st.selectbox(
        "Warna Jeruk",
        ["hijau", "kuning", "oranye"]
    )

    musim_panen = st.selectbox(
        "Musim Panen",
        ["kemarau", "hujan"]
    )

    st.divider()

    st.caption("⚙️ Orange Classifier v1.0")


data_baru = pd.DataFrame(
    [[
        diameter,
        berat,
        tebal_kulit,
        kadar_gula,
        asal_daerah,
        warna,
        musim_panen
    ]],
    columns=[
        "diameter",
        "berat",
        "tebal_kulit",
        "kadar_gula",
        "asal_daerah",
        "warna",
        "musim_panen"
    ]
)


col1, col2 = st.columns([1.15, 1], gap="large")

with col1:

    st.markdown(
        '<div class="section-title">📊 Ringkasan Karakteristik</div>',
        unsafe_allow_html=True
    )

    m1, m2 = st.columns(2)

    with m1:
        st.metric("Diameter", f"{diameter:.1f} cm")

    with m2:
        st.metric("Berat", f"{berat:.1f} g")

    m3, m4 = st.columns(2)

    with m3:
        st.metric("Tebal Kulit", f"{tebal_kulit:.2f} cm")

    with m4:
        st.metric("Kadar Gula", f"{kadar_gula:.1f} °")

    st.write("")

    st.markdown(
        '<div class="section-title">🌱 Informasi Tambahan</div>',
        unsafe_allow_html=True
    )

    st.markdown(f"""
    <div class="info-card">
        <div class="info-label">Asal Daerah</div>
        <div class="info-value">📍 {asal_daerah}</div>
        <hr>
        <div class="info-label">Warna Jeruk</div>
        <div class="info-value">🍊 {warna.capitalize()}</div>
        <hr>
        <div class="info-label">Musim Panen</div>
        <div class="info-value">🌤️ {musim_panen.capitalize()}</div>
    </div>
    """, unsafe_allow_html=True)

    with st.expander("🔍 Lihat Data Input Lengkap"):
        st.dataframe(
            data_baru,
            use_container_width=True,
            hide_index=True
        )

with col2:

    st.markdown(
        '<div class="section-title">🎯 Hasil Klasifikasi</div>',
        unsafe_allow_html=True
    )

    st.markdown("""
    <div class="info-card">
        <h4 style="color:#9C3F0C !important;">
            Siap melakukan prediksi?
        </h4>
        <p style="color:#49372B !important; font-size:13px;">
            Sistem akan menganalisis karakteristik fisik dan
            informasi jeruk menggunakan model Machine Learning.
        </p>
    </div>
    """, unsafe_allow_html=True)

    if st.button(
        "🍊 PREDIKSI KUALITAS JERUK",
        use_container_width=True,
        type="primary"
    ):

        prediksi = model.predict(data_baru)[0]

        probabilitas = model.predict_proba(data_baru)[0]

        confidence = max(probabilitas)

        st.markdown(f"""
        <div class="result-card">
            <div class="result-icon">🍊</div>
            <div class="result-label">HASIL PREDIKSI MODEL</div>
            <div class="result-value">{prediksi}</div>
            <p style="color:#67452F !important; font-size:13px;">
                Klasifikasi berdasarkan karakteristik jeruk yang dimasukkan.
            </p>
        </div>
        """, unsafe_allow_html=True)

        st.write("")

        st.markdown("### 📈 Tingkat Keyakinan Model")

        st.metric(
            "Confidence Score",
            f"{confidence * 100:.2f}%"
        )

        st.progress(float(confidence))

        st.caption(
            "Confidence merupakan probabilitas tertinggi yang "
            "dihasilkan oleh model, bukan jaminan kebenaran prediksi."
        )

        st.divider()

        st.markdown("### 📊 Probabilitas Setiap Kelas")

        hasil_probabilitas = pd.DataFrame({
            "Kelas": model.classes_,
            "Probabilitas": probabilitas
        })

        hasil_probabilitas["Persentase"] = (
            hasil_probabilitas["Probabilitas"] * 100
        ).round(2)

        st.bar_chart(
            hasil_probabilitas.set_index("Kelas")["Persentase"],
            horizontal=True
        )

        st.dataframe(
            hasil_probabilitas[["Kelas", "Persentase"]],
            use_container_width=True,
            hide_index=True
        )

        st.balloons()

    else:

        st.markdown("""
        <div style="
            background:#FFF7ED;
            border:2px dashed #F5C28E;
            border-radius:18px;
            padding:45px 20px;
            text-align:center;
            margin-top:15px;
        ">
            <div style="font-size:55px;">🍊</div>
            <h3 style="color:#9C3F0C !important;">
                Belum Ada Prediksi
            </h3>
            <p style="color:#67452F !important; font-size:13px;">
                Atur parameter pada sidebar, kemudian klik
                tombol prediksi untuk melihat hasil klasifikasi.
            </p>
        </div>
        """, unsafe_allow_html=True)


st.divider()

st.markdown("""
<div class="footer">
    🍊 <b>Orange Quality Classifier</b><br>
    Machine Learning Classification Project<br>
    <br><br>
    © 2026 | Afin Faza
</div>
""", unsafe_allow_html=True)
