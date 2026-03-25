# 🌍 GeoVision Urban Mapper: Dual-Brain SAR Segmentation

GeoVision Urban Mapper is a live, end-to-end geospatial artificial intelligence pipeline. It leverages Sentinel-1 C-band Synthetic Aperture Radar (SAR) to perform high-resolution semantic segmentation of global urban and natural landscapes, completely bypassing the limitations of cloud cover and daylight.

This project features a side-by-side implementation of **U-Net++** and **DeepLabV3+** (both powered by EfficientNet-B4 encoders), allowing users to compare how different architectural paradigms (Edge Detection vs. Spatial Pyramid Pooling) interpret radar backscatter.

---

## ✨ Key Technical Features

* **Dual-Architecture Strategy:** Dynamically switch between U-Net++ (optimized for sharp boundaries) and DeepLabV3+ (optimized for broad landscape context).
* **SAR-NDI Upgrade:** Replaces the standard 2-channel (VV/VH) input with a 3-channel tensor that includes a custom Normalized Difference Index `(VV-VH)/(VV+VH)`, significantly boosting Water and Urban accuracy.
* **On-the-Fly Despeckling:** Integrates a 3x3 median filter directly into the DataLoader and Inference pipelines to eliminate SAR speckle noise before feature extraction.
* **Combined Elite Loss:** Uses a custom `CombinedLoss` function (Tversky Loss + Weighted Cross-Entropy) to heavily penalize False Negatives while forcing the network to pay 3x attention to difficult minority classes (like Barren land).
* **Two-Stage Training:** Employs a rigorous transfer learning protocol: Stage 1 freezes the ImageNet encoder to warm up the decoder, and Stage 2 unfreezes the full network using a Cosine Annealing Learning Rate scheduler.
* **8-Way TTA & Fading Window Stitching:** Uses Test-Time Augmentation (flips/rotations) and a 2D mathematical fading window to stitch 256x256 patches into buttery-smooth, seamless city-scale maps.

---

## 📂 Project Structure

    geospatial_urban_mapping/
    │
    ├── data/
    │   ├── raw/             # Auto-downloaded training data (images/ and labels/)
    │   ├── test/            # Auto-downloaded evaluation data
    │   └── inference/       # Staging area for fresh, real-world dashboard predictions
    │
    ├── results/             # Saved .pth weights, metrics, and visual reports
    │
    ├── src/
    │   ├── model.py         # Unified architecture registry (SMP U-Net++ & DeepLabV3+)
    │   ├── data_loader.py   # Dataset class with dynamic cropping and adversarial noise
    │   └── stitch_predict.py# Seamless patch-stitching algorithm
    │
    ├── main.py              # Master Two-Stage Training Script
    ├── eval_test.py         # TTA Evaluation and Visual Report Generator
    ├── inference.py         # Core geocoding and mapping engine
    ├── app.py               # Streamlit interactive dashboard
    ├── requirements.txt     # Python dependencies
    └── README.md            

## 🚀 Quick Start Guide

### 1. Setup & Authentication
Install dependencies and authenticate your Earth Engine account.
    
    pip install -r requirements.txt
    
    earthengine authenticate --auth_mode=notebook

*(Note: For Earth Engine, click the generated link, log in, select your registered Google Cloud Project, and paste the authorization code back into the terminal).*

### 2. Train & Evaluate (Backend)
Train the models and generate your evaluation metrics/visual reports:

    python main.py                
    
    python eval_test.py             

### 3. Launch Interactive Dashboard (Frontend)
If running locally, use `streamlit run app.py`. 

If running on a remote server/datalab, use a Cloudflare tunnel (requires 2 terminals):

**Terminal 1 (Start Streamlit):**

    streamlit run app.py --server.port 8502 --server.address 0.0.0.0 --server.headless true --server.enableCORS false --server.enableXsrfProtection false

**Terminal 2 (Open Tunnel):**

    wget -qO cloudflared-linux-amd64 https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 && chmod +x cloudflared-linux-amd64
    
    ./cloudflared-linux-amd64 tunnel --url http://localhost:8502

*Wait for Terminal 2 to output a secure link (e.g., `https://random-words.trycloudflare.com`) and click it to view your live dashboard!*

---

## 📊 Segmentation Classes Reference

| Class ID | Name | Color | Description |
| :---: | :--- | :---: | :--- |
| 0 | **Water** | 🟦 Blue | Oceans, rivers, lakes |
| 1 | **Vegetation** | 🟩 Green | Forests, crops, grass |
| 2 | **Urban** | 🟥 Red | Buildings, roads, infrastructure |
| 3 | **Barren** | 🟧 Orange | Sand, bare soil, rock |