import streamlit as st
import pandas as pd
import pickle
import matplotlib.pyplot as plt
import warnings
import numpy as np

# --- Page Setting ---
st.set_page_config(
    page_title="AirQuality Forecast",
    page_icon="🌤",
    layout="wide",
    initial_sidebar_state="expanded"
)

warnings.filterwarnings("ignore")

st.markdown("""
    <style>
    /* Global Styles */
    .stApp {
        background: #f8fafc !important;
    }
    .main .block-container {
        background: #f8fafc !important;
        padding: 2rem !important;
    }
    
    /* Headers */
    .main-header {
        font-size: 2.8rem;
        font-weight: 800;
        color: #1e3a8a;
        margin-bottom: 0.5rem;
        border-left: 6px solid #2563eb;
        padding-left: 1rem;
    }
    .sub-header {
        font-size: 1rem;
        color: #475569;
        margin-bottom: 2rem;
        padding-left: 1.5rem;
    }
    
    /* Remove ALL rounded corners */
    * {
        border-radius: 0px !important;
    }
    
    /* Sidebar Styling */
    section[data-testid="stSidebar"] {
        background: #ffffff !important;
        border-right: 3px solid #2563eb !important;
    }
    section[data-testid="stSidebar"] > div {
        background: #ffffff !important;
    }
    section[data-testid="stSidebar"] h3 {
        color: #1e3a8a !important;
        font-weight: 700 !important;
        border-bottom: 3px solid #2563eb;
        padding-bottom: 0.5rem;
    }
    section[data-testid="stSidebar"] .stMarkdown {
        color: #334155 !important;
    }
    
    /* Buttons */
    .stButton>button {
        width: 100%;
        border-radius: 0px !important;
        height: 3.5rem;
        font-weight: 700;
        font-size: 1.1rem;
        background: #2563eb !important;
        border: none !important;
        color: white !important;
        transition: all 0.2s ease;
        box-shadow: 0 0 0 0 rgba(37, 99, 235, 0) !important;
    }
    .stButton>button:hover {
        background: #1e40af !important;
        transform: translateY(-1px);
        box-shadow: 0 4px 0 0 rgba(30, 64, 175, 1) !important;
    }
    .stButton>button:active {
        transform: translateY(2px);
        box-shadow: 0 1px 0 0 rgba(30, 64, 175, 1) !important;
    }
    
    /* Download Button */
    .stDownloadButton>button {
        width: 100%;
        border-radius: 0px !important;
        height: 3rem;
        font-weight: 600;
        background: #2563eb !important;
        border: 2px solid #2563eb !important;
        color: white !important;
    }
    .stDownloadButton>button:hover {
        background: #1e40af !important;
        border: 2px solid #1e40af !important;
    }
    
    /* Metrics Cards */
    div[data-testid="metric-container"] {
        background: #ffffff !important;
        padding: 1.5rem !important;
        border: 2px solid #e2e8f0 !important;
        border-radius: 0px !important;
        box-shadow: 0 1px 3px rgba(0, 0, 0, 0.1) !important;
        transition: all 0.2s ease;
    }
    div[data-testid="metric-container"]:hover {
        border-color: #2563eb !important;
        box-shadow: 0 4px 6px rgba(37, 99, 235, 0.1) !important;
    }
    div[data-testid="stMetricValue"] {
        font-size: 2.2rem;
        font-weight: 800;
        color: #1e3a8a !important;
    }
    div[data-testid="stMetricLabel"] {
        color: #64748b !important;
        font-weight: 600 !important;
        font-size: 0.9rem !important;
    }
    div[data-testid="stMetricDelta"] {
        font-weight: 600 !important;
    }
    
    /* Info & Success Boxes */
    .stAlert {
        border-radius: 0px !important;
        border-left: 4px solid !important;
        font-weight: 500 !important;
        padding: 1rem 1.5rem !important;
    }
    .stInfo {
        background: #eff6ff !important;
        border-left-color: #2563eb !important;
        color: #1e40af !important;
    }
    .stSuccess {
        background: #f0fdf4 !important;
        border-left-color: #16a34a !important;
        color: #15803d !important;
    }
    .stError {
        background: #fef2f2 !important;
        border-left-color: #dc2626 !important;
        color: #991b1b !important;
    }
    
    /* Table Styling */
    .stDataFrame {
        border-radius: 0px !important;
        border: 2px solid #e2e8f0 !important;
    }
    div[data-testid="stDataFrame"] > div {
        border-radius: 0px !important;
        background: #ffffff !important;
    }
    thead tr th {
        background: #1e3a8a !important;
        color: white !important;
        font-weight: 700 !important;
        border-radius: 0px !important;
        padding: 1rem !important;
        border: none !important;
    }
    tbody tr td {
        background: #ffffff !important;
        color: #334155 !important;
        border-bottom: 1px solid #e2e8f0 !important;
        padding: 0.75rem 1rem !important;
    }
    tbody tr:hover td {
        background: #f1f5f9 !important;
    }
    
    /* Slider */
    .stSlider > div > div > div {
        background: #2563eb !important;
    }
    .stSlider > div > div {
        background: #e2e8f0 !important;
    }
    
    /* Section Headers */
    h1, h2, h3, h4, h5, h6 {
        color: #1e3a8a !important;
        font-weight: 700 !important;
    }
    
    /* Text Colors */
    p, span, div, label {
        color: #334155 !important;
    }
    
    /* Divider */
    hr {
        border: none !important;
        border-top: 2px solid #e2e8f0 !important;
        margin: 2rem 0 !important;
    }
    
    /* Remove Streamlit Branding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    </style>
""", unsafe_allow_html=True)

# --- Model Load ---
@st.cache_resource
def load_model():
    try:
        with open('model_arima.pkl', 'rb') as f:
            return pickle.load(f)
    except FileNotFoundError:
        return None

model = load_model()

# --- Title ---
st.markdown('<div class="main-header">Peramalan Kualitas Udara</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">Metode ARIMA (AutoRegressive Integrated Moving Average)</div>', unsafe_allow_html=True)

if model is None:
    st.error("File 'model_arima.pkl' belum ada. Jalankan 'ARIMA.py' terlebih dahulu!")
    st.stop()

# --- Sidebar ---
with st.sidebar:
    st.markdown("### Pengaturan Prediksi")
    st.markdown("---")
    
    steps = st.slider(
        "Durasi Peramalan (Jam)",
        min_value=1,
        max_value=72,
        value=24,
        help="Pilih berapa jam ke depan yang ingin diramalkan"
    )
    
    st.markdown("")
    run_btn = st.button("Mulai Prediksi", use_container_width=True)
    
    st.markdown("---")
    st.markdown("### Informasi Model")
    st.markdown("""
    *Model:* ARIMA  
    *Data:* Kadar CO  
    *Interval:* Per Jam
    """)

# --- Main Logic ---
if run_btn:
    with st.spinner('Memproses data dan menghasilkan prediksi...'):
        # Data Load
        y_hist = model.data.orig_endog.iloc[-100:].values
        x_hist = np.arange(len(y_hist)) 
        
        forecast = model.get_forecast(steps=steps)
        y_pred_raw = forecast.predicted_mean.values
        conf_int_raw = forecast.conf_int().values
    
        # Logic Seamless Join 
        last_hist_val = y_hist[-1]
        last_hist_idx = x_hist[-1]
        
        y_pred_plot = np.insert(y_pred_raw, 0, last_hist_val)
        x_pred_plot = np.arange(last_hist_idx, last_hist_idx + len(y_pred_plot))
        
        first_ci = conf_int_raw[0]
        conf_int_plot = np.vstack([first_ci, conf_int_raw])
        
        # Visualisasi Metrics
        last_val = y_hist[-1]
        next_val = y_pred_raw[0]
        delta_val = next_val - last_val
        
        st.markdown("## Ringkasan Prediksi")
        st.markdown("")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric(
                label="Kadar CO Terakhir",
                value=f"{last_val:.2f}",
                help="Nilai terakhir dari data historis"
            )
        
        with col2:
            st.metric(
                label="Prediksi Jam Berikutnya",
                value=f"{next_val:.2f}",
                delta=f"{delta_val:.4f}",
                delta_color="inverse",
                help="Prediksi untuk 1 jam ke depan"
            )
        
        with col3:
            st.metric(
                label="Durasi Prediksi",
                value=f"{steps} Jam",
                help="Total periode peramalan"
            )
        
        st.markdown("---")
        
        # Visualisasi Trend
        st.markdown("## Visualisasi Trend Peramalan")
        st.markdown("")
        
        plt.style.use('default')
        fig, ax = plt.subplots(figsize=(15, 7))
        fig.patch.set_facecolor('white')
        ax.set_facecolor('#f8fafc')
        
        ax.plot(x_hist, y_hist, label='Data Historis', color='#1e40af', linewidth=2.5, marker='o', markersize=4)
        ax.plot(x_pred_plot, y_pred_plot, label='Prediksi', color='#2563eb', linestyle='--', linewidth=3, marker='s', markersize=5)
        ax.fill_between(x_pred_plot, conf_int_plot[:, 0], conf_int_plot[:, 1], color='#93c5fd', alpha=0.3, label='')
        
        ax.set_xlabel("Waktu Relatif (Jam)", fontsize=13, fontweight='bold', color='#1e3a8a')
        ax.set_ylabel("Kadar CO (GT)", fontsize=13, fontweight='bold', color='#1e3a8a')
        ax.set_title(f"Peramalan Kualitas Udara - {steps} Jam ke Depan", fontsize=16, fontweight='bold', pad=20, color='#1e3a8a')
        ax.legend(loc='best', frameon=True, shadow=False, fontsize=11, fancybox=False)
        ax.grid(True, alpha=0.3, linestyle='-', linewidth=0.5, color='#cbd5e1')
        
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['left'].set_color('#94a3b8')
        ax.spines['bottom'].set_color('#94a3b8')
        
        ax.tick_params(colors='#475569', labelsize=10)
        
        st.pyplot(fig)
        
        st.markdown("---")
        
        # Table & Download
        st.markdown("## Detail Data Prediksi")
        st.markdown("")
        
        df_hasil = pd.DataFrame({
            "Jam Ke-": range(1, steps+1),
            "Prediksi CO": y_pred_raw,
            "Batas Bawah": conf_int_raw[:, 0],
            "Batas Atas": conf_int_raw[:, 1]
        })
        
        col_table, col_export = st.columns([2.5, 1])
        
        with col_table:
            st.dataframe(
                df_hasil.style.format({
                    "Prediksi CO": "{:.4f}",
                    "Batas Bawah": "{:.4f}",
                    "Batas Atas": "{:.4f}"
                }),
                use_container_width=True,
                height=450
            )
        
        with col_export:
            st.markdown("### Ekspor Data")
            st.markdown("")
            
            st.download_button(
                label="Download CSV",
                data=df_hasil.to_csv(index=False).encode('utf-8'),
                file_name='hasil_forecast_co.csv',
                mime='text/csv',
                use_container_width=True
            )
            
            st.markdown("")
            st.success(f"Data siap diunduh")
            
            st.markdown("")
            st.info(f"Total: {len(df_hasil)} data point")

else:
    st.markdown("")
    st.markdown("")
    st.info("Silakan atur parameter dan tekan tombol 'Mulai Prediksi' di sidebar untuk memulai peramalan.")