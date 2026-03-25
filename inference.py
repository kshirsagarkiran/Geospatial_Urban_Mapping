import os
import argparse
import torch
import numpy as np
import rasterio
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from sklearn.metrics import confusion_matrix
import ee
import geemap
from geopy.geocoders import Nominatim
import sys
from scipy.ndimage import median_filter

# --- NEW: Import our unified Model Registry ---
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), 'src')))
from src.model import UNetPlusPlus, DeepLabV3Plus

def geocode_city(city_name):
    print(f"🌍 Searching for coordinates: {city_name}...")
    geolocator = Nominatim(user_agent="urban_mapper_ai")
    location = geolocator.geocode(city_name)
    
    if not location:
        raise ValueError(f"Could not find coordinates for {city_name}.")
        
    lat, lon = location.latitude, location.longitude
    print(f"📍 Found {city_name} at Lat: {lat:.4f}, Lon: {lon:.4f}")
    
    buffer = 0.05 
    return ee.Geometry.Rectangle([lon - buffer, lat - buffer, lon + buffer, lat + buffer])

def download_data_for_inference(roi, out_s1_path, out_lc_path):
    print("🛰️ Downloading Radar and Ground Truth from Google Earth Engine...")
    s1 = ee.ImageCollection('COPERNICUS/S1_GRD') \
        .filterBounds(roi).filterDate('2020-01-01', '2021-12-31') \
        .filter(ee.Filter.listContains('transmitterReceiverPolarisation', 'VV')) \
        .filter(ee.Filter.listContains('transmitterReceiverPolarisation', 'VH')) \
        .filter(ee.Filter.eq('instrumentMode', 'IW')) \
        .select(['VV', 'VH']).mean().clip(roi)
        
    dw = ee.ImageCollection('GOOGLE/DYNAMICWORLD/V1') \
        .filterBounds(roi).filterDate('2020-01-01', '2021-12-31') \
        .select('label').mode().clip(roi)
        
    geemap.ee_export_image(s1, filename=out_s1_path, scale=10, region=roi)
    geemap.ee_export_image(dw, filename=out_lc_path, scale=10, region=roi)
    print("✅ Data download complete.")

# --- UPDATED: Added 'model_choice' parameter ---
def run_inference_and_evaluate(model_path, s1_path, lc_path, out_img_path, city_name, model_choice="U-Net++ (EfficientNet-B4)"):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🧠 Running {model_choice} Segmentation on {device}...")

    # --- DYNAMIC ARCHITECTURE SELECTION ---
    if "U-Net++" in model_choice:
        model = UNetPlusPlus(n_classes=4, n_channels=3).to(device)
    else:
        model = DeepLabV3Plus(n_classes=4, n_channels=3).to(device)
        
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    cmap = ListedColormap(['#1f77b4', '#2ca02c', '#d62728', '#ff7f0e'])
    mapping = np.array([0, 1, 1, 1, 1, 1, 2, 3, 3])
    classes = ['Water', 'Vegetation', 'Urban', 'Barren']

    with rasterio.open(s1_path) as src_s1, rasterio.open(lc_path) as src_lc:
        img = src_s1.read([1, 2])
        img = np.nan_to_num(img)
        img = np.clip(img, -35.0, 5.0)
        img = (img + 35.0) / 40.0
        
        # --- DESPECKLING UPGRADE ---
        img[0] = median_filter(img[0], size=3)
        img[1] = median_filter(img[1], size=3)
        
        # --- SAR-NDI UPGRADE ---
        vv = img[0]
        vh = img[1]
        ratio = (vv - vh) / (vv + vh + 1e-6)
        ratio = (ratio + 1.0) / 2.0
        img = np.stack([vv, vh, ratio], axis=0)
        
        lbl = src_lc.read(1).astype(int)
        lbl = np.clip(lbl, 0, 8)
        lbl = mapping[lbl]

        min_h, min_w = min(img.shape[1], lbl.shape[0]), min(img.shape[2], lbl.shape[1])
        img = img[:, :min_h, :min_w]
        lbl = lbl[:min_h, :min_w]

        output_accum = torch.zeros((4, min_h, min_w), device=device)
        count_accum = torch.zeros((1, min_h, min_w), device=device)
        patch_size, stride = 256, 64  
        
        window_1d = np.concatenate([np.linspace(0.1, 1.0, 128), np.linspace(1.0, 0.1, 128)])
        window_2d = torch.from_numpy(window_1d[:, None] * window_1d[None, :]).float().to(device)
        
        for y in range(0, min_h, stride):
            for x in range(0, min_w, stride):
                y1, y2 = y, min(y + patch_size, min_h)
                x1, x2 = x, min(x + patch_size, min_w)
                
                if y2 - y1 < patch_size: y1 = max(0, y2 - patch_size)
                if x2 - x1 < patch_size: x1 = max(0, x2 - patch_size)
                    
                patch = img[:, y1:y2, x1:x2]
                patch_t = torch.from_numpy(patch).float().unsqueeze(0).to(device)
                
                with torch.no_grad():
                    out = model(patch_t).squeeze(0)
                    
                output_accum[:, y1:y2, x1:x2] += out * window_2d
                count_accum[:, y1:y2, x1:x2] += window_2d
                
        final_logits = output_accum / count_accum
        pred = torch.argmax(final_logits, dim=0).cpu().numpy()

        cm = confusion_matrix(lbl.flatten(), pred.flatten(), labels=[0, 1, 2, 3])
        TP = np.diag(cm)
        FP = cm.sum(axis=0) - TP
        FN = cm.sum(axis=1) - TP
        eps = 1e-6

        iou = TP / (TP + FP + FN + eps)
        f1 = 2 * TP / (2 * TP + FP + FN + eps)

        print(f"\n📊 --- METRICS FOR {city_name.upper()} ---")
        print(f"{'Class':<12} | {'IoU':<6} | {'F1':<6}")
        print("-" * 30)
        for i, c in enumerate(classes):
            print(f"{c:<12} | {iou[i]:.2f}   | {f1[i]:.2f}")
        print("-" * 30)
        print(f"🚀 {model_choice} mIoU for this map: {np.mean(iou):.2f}\n")

        fig, axes = plt.subplots(1, 4, figsize=(24, 6))
        axes[0].imshow(img[0], cmap='gray'); axes[0].set_title('Satellite Radar (VV Despeckled)'); axes[0].axis('off')
        axes[1].imshow(lbl, cmap=cmap, vmin=0, vmax=3); axes[1].set_title('Ground Truth (Dynamic World)'); axes[1].axis('off')
        
        # --- DYNAMIC TITLE FOR PLOT ---
        axes[2].imshow(pred, cmap=cmap, vmin=0, vmax=3); axes[2].set_title(f'{model_choice} Prediction'); axes[2].axis('off')
        axes[3].imshow(img[0], cmap='gray'); axes[3].imshow(pred, cmap=cmap, vmin=0, vmax=3, alpha=0.4); axes[3].set_title('Full Map Overlay'); axes[3].axis('off')
        
        plt.tight_layout()
        plt.savefig(out_img_path, dpi=150, bbox_inches='tight', facecolor='white')
        plt.close(fig)
        print(f"🎨 Visual Report generated successfully: {out_img_path}")

def main():
    parser = argparse.ArgumentParser(description="Map and Evaluate any city in the world using Sentinel-1 Radar.")
    parser.add_argument("--city", type=str, required=True, help="City name to map (e.g., 'Las Vegas')")
    # --- NEW: Command Line Argument for Model Choice ---
    parser.add_argument("--model", type=str, default="U-Net++ (EfficientNet-B4)", choices=["U-Net++ (EfficientNet-B4)", "DeepLabV3+"], help="Choose architecture")
    args = parser.parse_args()

    inf_img_dir = os.path.abspath('data/inference/images')
    inf_lbl_dir = os.path.abspath('data/inference/labels')
    res_path = os.path.abspath('results')
    
    os.makedirs(inf_img_dir, exist_ok=True)
    os.makedirs(inf_lbl_dir, exist_ok=True)
    os.makedirs(res_path, exist_ok=True)

    city_clean = args.city.strip().replace(" ", "_").lower()
    
    s1_path = os.path.join(inf_img_dir, f's1_{city_clean}.tif')
    lc_path = os.path.join(inf_lbl_dir, f'lc_{city_clean}.tif')
    out_map_path = os.path.join(res_path, f'EVAL_{city_clean.upper()}.png')
    
    # --- DYNAMIC PATH RESOLUTION ---
    if "U-Net++" in args.model:
        model_p = os.path.join(res_path, 'global_urban_final.pth')
    else:
        model_p = os.path.join(res_path, 'deeplabv3plus_final.pth')

    if not os.path.exists(model_p):
        print(f"❌ Error: Trained weights for {args.model} not found at {model_p}.")
        return

    try: ee.Initialize()
    except Exception: ee.Authenticate(auth_mode='notebook'); ee.Initialize()

    roi = geocode_city(args.city)
    
    if not (os.path.exists(s1_path) and os.path.exists(lc_path)):
        download_data_for_inference(roi, s1_path, lc_path)
    else:
        print(f"♻️ TIF data for '{args.city}' already exists! Skipping download.")
    
    # Pass the model choice argument
    run_inference_and_evaluate(model_p, s1_path, lc_path, out_map_path, args.city, args.model)

if __name__ == '__main__':
    main()