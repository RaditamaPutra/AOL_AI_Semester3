import streamlit as st
import pandas as pd
import joblib
import plotly.express as px
from pathlib import Path

st.set_page_config(
    page_title="AI Policy Analytics | Peta Emisi",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(__file__).parent
NEW_FEATURES = ['CarTotal', 'MotorTotal', 'TrafficCongestion', 'AvgSpeed']
MODEL_PATH = BASE_DIR / 'RDM_py37.pkl'
DATA_PATH = BASE_DIR / 'DatasetAI.csv'

CITY_COORDINATES = {
    'Jakarta': {'lat': -6.2088, 'lon': 106.8456, 'Province': 'DKI Jakarta'},
    'Surabaya': {'lat': -7.2608, 'lon': 112.7303, 'Province': 'Jawa Timur'},
    'Bandung': {'lat': -6.9175, 'lon': 107.6191, 'Province': 'Jawa Barat'},
    'Medan': {'lat': 3.5952, 'lon': 98.6776, 'Province': 'Sumatera Utara'},
    'Semarang': {'lat': -6.9667, 'lon': 110.4167, 'Province': 'Jawa Tengah'},
    'Makassar': {'lat': -5.1477, 'lon': 119.4327, 'Province': 'Sulawesi Selatan'},
}

st.markdown("""
<style>
html, body, .main {
    font-size: 0.9em; 
}
h1 { 
    font-size: 2.2em; 
    color: #1DB954; 
    font-weight: 900; 
}
h2 { font-size: 1.5em; border-bottom: 2px solid #1f1f1f; padding-bottom: 5px; color: #FFFFFF; }
h3 { font-size: 1.1em; color: #FFFFFF; }

.stMetric {
    background-color: #1f1f1f; 
    padding: 15px 20px; 
    border-radius: 8px; 
    border-left: 5px solid #1DB954; 
    box-shadow: 0 4px 8px rgba(0, 0, 0, 0.4);
    margin-bottom: 10px;
    color: white;
}

.st-emotion-cache-1kyxisp, .st-emotion-cache-13crvde {
    background-color: #121212; 
    color: white;
    padding: 1rem;
}

.st-emotion-cache-1kxjgyk { 
    background-color: #1f1f1f;
}

.stSlider > div > div > div:nth-child(2) {
    background: #1DB954;
}
.st-emotion-cache-19t5g7r {
    color: #1DB954;
}

.stDataFrame {
    border: 1px solid #1DB954;
    border-radius: 5px;
}
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_resources():
    try:
        model_rf = joblib.load(MODEL_PATH)
        df = pd.read_csv(DATA_PATH)
        return model_rf, df
    except FileNotFoundError:
        st.error(f"❌ ERROR: File sumber daya tidak ditemukan. Pastikan '{DATA_PATH.name}' dan '{MODEL_PATH.name}' berada di folder aplikasi.")
        return None, None

def what_if_analysis(model, baseline_features, car_reduction_percent, motor_reduction_percent, speed_increase_kph, congestion_reduction_percent):
    
    new_cars = baseline_features['CarTotal'].iloc[0] * (1 - car_reduction_percent / 100)
    new_motorbikes = baseline_features['MotorTotal'].iloc[0] * (1 - motor_reduction_percent / 100)
    
    new_speed = baseline_features['AvgSpeed'].iloc[0] + speed_increase_kph
    
    congestion_reduction_from_speed = speed_increase_kph * 1 
    congestion_after_speed = baseline_features['TrafficCongestion'].iloc[0] - congestion_reduction_from_speed
    
    congestion_after_infrastructure = congestion_after_speed * (1 - congestion_reduction_percent / 100)
    
    new_congestion = max(0, congestion_after_infrastructure) 
    
    scenario_input = pd.DataFrame({
        'CarTotal': [new_cars],
        'MotorTotal': [new_motorbikes],
        'TrafficCongestion': [new_congestion],
        'AvgSpeed': [new_speed]
    })
    
    predicted_emission = model.predict(scenario_input)[0]
    
    return predicted_emission, scenario_input

def create_emission_map(df_full, selected_year):
    
    df_map = df_full[df_full['Year'] == selected_year].copy()
    df_map.rename(columns={'EmmisionTotal': 'Total_Emisi_Ton'}, inplace=True)
    
    coords_df = pd.DataFrame.from_dict(CITY_COORDINATES, orient='index').reset_index().rename(columns={'index': 'City'})
    df_map = pd.merge(df_map, coords_df, on='City', how='left')
    
    df_map.dropna(subset=['lat', 'lon'], inplace=True)
    
    if df_map.empty:
        return None

    fig = px.scatter_mapbox(df_map,
                            lat="lat",
                            lon="lon",
                            color="Total_Emisi_Ton",
                            size="Total_Emisi_Ton", 
                            hover_name="City",
                            hover_data={"Total_Emisi_Ton": ":,.0f", "lat": False, "lon": False},
                            color_continuous_scale=px.colors.sequential.Viridis,
                            zoom=3.5, 
                            center={"lat": -2.0, "lon": 118.0},
                            mapbox_style="carto-darkmatter",
                            title=f"Distribusi Emisi Kota (Baseline {selected_year})"
                           )
    
    fig.update_layout(height=400, margin={"r":0,"t":40,"l":0,"b":0})
    return fig

model_rf, df = load_resources()

if model_rf is not None and not df.empty:
    
    st.title("🚗💨 AI POLICY ANALYTICS: PREDIKSI EMISI CO₂")
    st.markdown("Alat simulasi **Analisis Kebijakan Transportasi Perkotaan** menggunakan Model **Random Forest**.")
    st.success(f"✅ Model **{MODEL_PATH.name}** berhasil dimuat.")
    

    st.sidebar.header("⚙️ Konfigurasi & Skenario Input")
    st.sidebar.info("Pilih data historis sebagai Baseline, kemudian atur kebijakan 'What-If' di bawah.")
    
    city_options = sorted(df['City'].unique().tolist())
    selected_city = st.sidebar.selectbox("1. Pilih Kota Analisis:", city_options)
    
    year_options = sorted(df['Year'].unique().tolist(), reverse=True)
    selected_year = st.sidebar.selectbox("2. Pilih Tahun Baseline:", year_options)
    
    try:
        baseline_data_row = df[(df['City'] == selected_city) & (df['Year'] == selected_year)]
        if baseline_data_row.empty:
            st.error(f"Data untuk **{selected_city}** pada tahun **{selected_year}** tidak ditemukan.")
            st.stop()
            
        baseline_data = baseline_data_row.iloc[0]
        
    except Exception:
        st.error("Terjadi kesalahan saat memuat data baseline.")
        st.stop()
        
    baseline_features = baseline_data[NEW_FEATURES].to_frame().T
    baseline_emission = model_rf.predict(baseline_features)[0]

    st.sidebar.markdown("---")
    st.sidebar.subheader("3. Modifikasi Kebijakan (What-if)")
    
    st.sidebar.markdown("**A. 🚌 Reduksi Volume**")
    car_reduction = st.sidebar.slider("Pengurangan Mobil (%)", 0, 50, 10, step=5)
    motor_reduction = st.sidebar.slider("Pengurangan Motor (%)", 0, 50, 15, step=5)
    
    st.sidebar.markdown("**B. 🚦 Kelancaran Lalu Lintas**")
    speed_increase = st.sidebar.slider("Peningkatan Kecepatan Rata-rata (km/jam)", 0, 10, 5, step=1)
    
    st.sidebar.markdown("**C. 🏗️ Infrastruktur**")
    congestion_reduction = st.sidebar.slider("Pengurangan Kemacetan Langsung (%)", 0, 30, 0, step=5, help="Simulasi dampak pembangunan yang mengurangi TrafficCongestion secara langsung.")
    
   
    scenario_emission, scenario_input = what_if_analysis(
        model_rf, baseline_features, car_reduction, motor_reduction, speed_increase, congestion_reduction
    )
    emission_reduction = baseline_emission - scenario_emission
    percent_reduction = (emission_reduction / baseline_emission) * 100
    
    
    st.header(f"Ringkasan Dampak Kebijakan di **{selected_city}**")
    

    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("📊 Emisi Baseline", f"{baseline_emission:,.0f} Ton", help=f"Emisi terprediksi di Tahun {selected_year}")
    
    with col2:
        st.metric("✨ Emisi Skenario", f"{scenario_emission:,.0f} Ton")
        
    with col3:
        st.metric("🚀 Penurunan Emisi", 
                  f"{emission_reduction:,.0f} Ton", 
                  delta=f"-{percent_reduction:.2f} %", 
                  delta_color="inverse")
    
    st.markdown("---")
    
    
    col4, col5 = st.columns([5, 5]) 
    
    with col4:
        
        st.subheader("📚 Detail Perbandingan Input & Output")
        with st.container(border=True):
            emission_output = pd.DataFrame({
                'EmmisionTotal': [baseline_emission, scenario_emission]
            }, index=['Baseline', 'Skenario'])
            
            input_comparison = pd.concat([baseline_features, scenario_input])
            input_comparison.index = ['Baseline', 'Skenario']
            
            final_comparison = pd.concat([input_comparison, emission_output], axis=1)
            
            display_names = {
                'CarTotal': 'Total Mobil',
                'MotorTotal': 'Total Motor',
                'TrafficCongestion': 'Kemacetan (%)',
                'AvgSpeed': 'Kecepatan (km/jam)',
                'EmmisionTotal': 'Emisi CO₂ (Ton)'
            }
            
            st.dataframe(
                final_comparison.T
                .applymap('{:,.0f}'.format)
                .rename(index=display_names)
                .style.apply(lambda x: ['background-color: #0d281a; color: #1DB954' if x.name == 'Emisi CO₂ (Ton)' else '' for i in x], axis=1),
                use_container_width=True
            )
            st.caption("Perbandingan kondisi transportasi dan hasil emisi antara kondisi awal dan skenario kebijakan.")

        st.markdown("\n")
        
        st.subheader("🗺️ Peta Emisi Regional")
        with st.container(border=True):
            emission_map = create_emission_map(df, selected_year)
            if emission_map:
                st.plotly_chart(emission_map, use_container_width=True)
                st.caption(f"2. Peta Titik Emisi Kota (Tahun {selected_year}). Ukuran dan warna titik menunjukkan besarnya emisi.")
            else:
                st.warning("Data geospasial tidak lengkap untuk menampilkan peta.")


    with col5:
        st.subheader("📈 Visualisasi Efektivitas Kebijakan")
        
        with st.container(border=True):
            chart_data_scenario = pd.DataFrame({
                'Kondisi': ['Baseline', 'Skenario'],
                'Emisi CO₂ (Ton)': [baseline_emission, scenario_emission]
            })
            st.bar_chart(chart_data_scenario.set_index('Kondisi'), height=250)
            st.caption("1. Perbandingan Emisi Skenario.")

        st.markdown("\n")
        
        st.subheader("🌍 Perbandingan Regional Emisi")

        with st.container(border=True):
            df_comparison = df[df['Year'] == selected_year].copy()
            df_comparison = df_comparison.rename(columns={'EmmisionTotal': 'Total_Emisi_Ton'})
            df_top_cities = df_comparison.sort_values(by='Total_Emisi_Ton', ascending=False).head(6)
            
            st.bar_chart(
                df_top_cities.set_index('City')['Total_Emisi_Ton'],
                height=250
            )
            st.caption(f"3. Emisi Baseline kota-kota dengan kontribusi tertinggi pada Tahun {selected_year}.")
        
    st.markdown("---")
    st.caption("Alat ini dirancang menggunakan Model AI Random Forest.")