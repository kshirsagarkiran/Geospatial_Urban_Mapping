import streamlit as st
from PIL import Image
import os
import time
import ee
from inference import geocode_city, download_data_for_inference, run_inference_and_evaluate

# ---------------------------
# PAGE CONFIG & EE INIT
# ---------------------------
st.set_page_config(page_title="GeoVision Urban Mapper", page_icon="🌍", layout="wide", initial_sidebar_state="expanded")

@st.cache_resource
def init_ee():
    try:
        ee.Initialize()
        return True
    except Exception:
        st.error("Earth Engine Initialization Failed. Please run `ee.Authenticate()` in a notebook first.")
        return False

ee_ready = init_ee()

# ---------------------------
# CUSTOM CSS
# ---------------------------
st.markdown("""
<style>
    .main { background: linear-gradient(180deg, #08111f 0%, #0c1728 100%); color: white; }
    .block-container { padding-top: 1.5rem; padding-bottom: 2rem; max-width: 1250px; }
    .hero-box {
        background: linear-gradient(135deg, rgba(20,40,70,0.95), rgba(10,22,40,0.95));
        border: 1px solid rgba(255,255,255,0.08); border-radius: 18px;
        padding: 24px; box-shadow: 0 10px 30px rgba(0,0,0,0.25); margin-bottom: 18px;
    }
    .hero-title { font-size: 2rem; font-weight: 800; color: #f8fbff; margin-bottom: 0.2rem; }
    .hero-subtitle { font-size: 1rem; color: #b9c7d9; line-height: 1.6; }
    .card { background: rgba(255,255,255,0.05); border: 1px solid rgba(255,255,255,0.08); border-radius: 16px; padding: 16px 18px; box-shadow: 0 4px 18px rgba(0,0,0,0.15); }
    .section-title { font-size: 1.25rem; font-weight: 700; margin-top: 8px; margin-bottom: 10px; color: #eef6ff; }
    .legend-box { display: flex; align-items: center; gap: 10px; margin-bottom: 10px; padding: 10px; border-radius: 12px; background: rgba(255,255,255,0.04); }
    .color-dot { width: 18px; height: 18px; border-radius: 50%; display: inline-block; }
    .stButton > button { background: linear-gradient(90deg, #00c6ff, #0072ff); color: white; border: none; border-radius: 12px; padding: 0.65rem 1rem; font-weight: 700; width: 100%; }
</style>
""", unsafe_allow_html=True)

# ---------------------------
# SIDEBAR
# ---------------------------
with st.sidebar:
    st.markdown("## ⚙️ Analysis Control Panel")
    selected_city = st.text_input("🌍 Target City", value="Stuttgart", help="Enter any city in the world.")
    
    model_choice = st.selectbox(
        "🧠 Segmentation Model",
        ["U-Net++ (EfficientNet-B4)", "DeepLabV3+"]
    )
    run_analysis = st.button("🚀 Run AI Mapping")

# ---------------------------
# HEADER & INFO
# ---------------------------
st.markdown("""
<div class="hero-box">
    <div class="hero-title">🌍 GeoVision Urban Mapper</div>
    <div class="hero-subtitle">AI-powered geospatial dashboard. Enter any city on Earth, and our custom AI models will map buildings, vegetation, water, and barren land.</div>
</div>
""", unsafe_allow_html=True)

col1, col2 = st.columns([2, 1])
with col1:
    st.markdown('<div class="section-title">Project Overview</div>', unsafe_allow_html=True)
    st.markdown('<div class="card">Live Semantic Segmentation pipeline using C-band SAR to penetrate cloud cover and map urban landscapes globally.</div>', unsafe_allow_html=True)
with col2:
    st.markdown('<div class="section-title">Current Session</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="card"><b>Target:</b> {selected_city}<br><b>Brain:</b> {model_choice}<br><b>Status:</b> {"🟢 Online" if ee_ready else "🔴 Offline"}</div>', unsafe_allow_html=True)

left, right = st.columns([1.2, 2])
with left:
    st.markdown('<div class="section-title">Segmentation Legend</div>', unsafe_allow_html=True)
    for label, color in [("Water", "#1f77b4"), ("Vegetation", "#2ca02c"), ("Urban", "#d62728"), ("Barren", "#ff7f0e")]:
        st.markdown(f'<div class="legend-box"><span class="color-dot" style="background:{color};"></span><span>{label}</span></div>', unsafe_allow_html=True)
with right:
    st.markdown('<div class="section-title">Model Insight</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="card"><b>{model_choice}</b> selected.<br><br>Pipeline uses a 3x3 median filter and a custom SAR-NDI index for enhanced accuracy.</div>', unsafe_allow_html=True)

# ---------------------------
# ANALYSIS TRIGGER
# ---------------------------
if run_analysis and ee_ready:
    city_clean = selected_city.strip().replace(" ", "_").lower()
    inf_img_dir, inf_lbl_dir, res_path = os.path.abspath('data/inference/images'), os.path.abspath('data/inference/labels'), os.path.abspath('results')
    os.makedirs(inf_img_dir, exist_ok=True); os.makedirs(inf_lbl_dir, exist_ok=True)
    
    s1_path = os.path.join(inf_img_dir, f's1_{city_clean}.tif')
    lc_path = os.path.join(inf_lbl_dir, f'lc_{city_clean}.tif')
    out_map_path = os.path.join(res_path, f'EVAL_{city_clean.upper()}.png')
    
    # Check which model to load
    if "U-Net++" in model_choice:
        model_p = os.path.join(res_path, 'global_urban_final.pth')
    else:
        model_p = os.path.join(res_path, 'deeplabv3plus_final.pth')

    if not os.path.exists(model_p):
        st.error(f"❌ Trained weights for {model_choice} not found! Run the training script first.")
    else:
        st.markdown('<div class="section-title">Live AI Analysis</div>', unsafe_allow_html=True)
        status_text = st.empty()
        try:
            status_text.info(f"🌍 Geocoding {selected_city}...")
            roi = geocode_city(selected_city)
            if not (os.path.exists(s1_path) and os.path.exists(lc_path)):
                status_text.info("🛰️ Downloading live Sentinel-1 Radar data...")
                download_data_for_inference(roi, s1_path, lc_path)
            
            status_text.info(f"🧠 Running {model_choice}...")
            run_inference_and_evaluate(model_p, s1_path, lc_path, out_map_path, selected_city, model_choice)
            status_text.empty()
            
            if os.path.exists(out_map_path):
                img = Image.open(out_map_path)
                st.image(img, caption=f"High-Resolution AI Output: {selected_city.upper()}", use_container_width=True)
        except Exception as e:
            st.error(f"❌ Error: {e}")