import os
import argparse
import torch
import torch.optim as optim
import ee
import geemap
import segmentation_models_pytorch as smp

from src.data_loader import get_dataloader
from src.model import UNetPlusPlus, DeepLabV3Plus

TRAIN_REGIONS = {
    # Urban Regions
    "london": [-0.15, 51.48, -0.05, 51.55], "new_york": [-74.02, 40.70, -73.92, 40.80],
    "cairo": [31.20, 30.00, 31.30, 30.10], "mumbai": [72.80, 18.90, 72.90, 19.10],
    "tokyo": [139.70, 35.65, 139.80, 35.75], "dubai": [55.15, 25.05, 55.25, 25.15],
    "sao_paulo": [-46.70, -23.60, -46.60, -23.50], "sydney": [151.15, -33.90, 151.25, -33.80],
    "nairobi": [36.78, -1.32, 36.85, -1.27], "paris": [2.32, 48.84, 2.37, 48.87],
    "singapore": [103.82, 1.28, 103.87, 1.32], "los_angeles": [-118.27, 34.03, -118.23, 34.07],
    "moscow": [37.59, 55.73, 37.63, 55.77], "johannesburg": [28.03, -26.21, 28.07, -26.17],
    "mexico_city": [-99.14, 19.42, -99.11, 19.44], "seoul": [126.96, 37.53, 127.01, 37.56],
    "bangkok": [100.48, 13.72, 100.53, 13.77], "madrid": [-3.71, 40.41, -3.68, 40.44],
    "toronto": [-79.39, 43.65, -79.37, 43.66], "beijing_core": [116.35, 39.88, 116.42, 39.95], 
    "chicago_il": [-87.65, 41.85, -87.53, 41.97], "frankfurt_ger": [8.60, 50.05, 8.72, 50.17],
    "phoenix_az": [-112.10, 33.40, -111.98, 33.52], "bogota_col": [-74.10, 4.60, -73.98, 4.72],
    "riyadh_sau": [46.65, 24.65, 46.77, 24.77], "tehran_irn": [51.35, 35.65, 51.47, 35.77],
    "budapest_hun": [19.00, 47.45, 19.12, 47.57], "seattle_wa": [-122.40, 47.55, -122.28, 47.67],
    "dallas_tx": [-96.85, 32.75, -96.73, 32.87], "rio_de_janeiro": [-43.30, -23.00, -43.18, -22.88],
    # Nature Regions
    "amazon_forest": [-62.50, -3.10, -62.40, -3.00], "sahara_desert": [15.50, 25.50, 15.60, 25.60],
    "himalaya_hills": [85.30, 27.70, 85.40, 27.80], "botswana_delta": [22.50, -19.20, 22.60, -19.10],
    "australia_desert": [122.50, -21.50, 122.60, -21.40], "siberia_taiga": [105.30, 56.30, 105.40, 56.40],
    "mongolian_steppe": [105.00, 47.00, 105.10, 47.10], "congo_rainforest": [23.00, -2.00, 23.10, -1.90], 
    "canadian_tundra": [-100.00, 65.00, -99.90, 65.10], "arabian_desert": [48.00, 20.00, 48.10, 20.10], 
    "florida_everglades": [-80.80, 25.60, -80.70, 25.70], "gobi_desert": [103.00, 43.00, 103.10, 43.10],
    "lake_victoria_micro": [33.00, -1.00, 33.02, -0.98], "black_sea_micro": [35.00, 43.00, 35.02, 43.02],            
    "nevada_desert_micro": [-116.00, 38.00, -115.98, 38.02], "appalachian_mountains_micro": [-82.00, 36.00, -81.98, 36.02],            
    "colorado_rockies_micro": [-105.65, 40.25, -105.63, 40.27], "kansas_farm_micro": [-99.05, 39.05, -99.03, 39.07],   
    "death_valley_micro": [-116.85, 36.20, -116.83, 36.22], "arizona_scrub_micro": [-111.00, 35.00, -110.98, 35.02],
    "yellowstone_core": [-110.60, 44.50, -110.48, 44.62], "bavarian_forest": [13.10, 48.90, 13.22, 49.02],
    "sahara_deep": [12.00, 22.00, 12.12, 22.12], "gobi_deep": [105.00, 44.00, 105.12, 44.12],
    "amazon_deep": [-65.00, -5.00, -64.88, -4.88], "congo_deep": [25.00, -1.00, 25.12, -0.88], 
    "madagascar_forest": [47.80, -21.25, 47.92, -21.13], "atacama_desert": [-69.50, -24.50, -69.38, -24.38], 
    "hawaii_coast": [-156.10, 20.70, -155.98, 20.82] 
}

def fetch_data_dynamic(regions, output_dir):
    img_dir, lbl_dir = os.path.join(output_dir, 'images'), os.path.join(output_dir, 'labels')
    os.makedirs(img_dir, exist_ok=True); os.makedirs(lbl_dir, exist_ok=True)
    for name, coords in regions.items():
        s1_p, lc_p = os.path.join(img_dir, f"s1_{name}.tif"), os.path.join(lbl_dir, f"lc_{name}.tif")
        if os.path.exists(s1_p) and os.path.getsize(s1_p) > 50 and os.path.exists(lc_p) and os.path.getsize(lc_p) > 50: 
            continue
        print(f"🛰️ Fetching missing region: {name}...")
        roi = ee.Geometry.Rectangle(coords)
        s1 = ee.ImageCollection('COPERNICUS/S1_GRD').filterBounds(roi).filterDate('2020-01-01', '2021-12-31') \
            .filter(ee.Filter.listContains('transmitterReceiverPolarisation', 'VV')) \
            .filter(ee.Filter.listContains('transmitterReceiverPolarisation', 'VH')) \
            .filter(ee.Filter.eq('instrumentMode', 'IW')).select(['VV', 'VH']).mean().clip(roi)
        dw = ee.ImageCollection('GOOGLE/DYNAMICWORLD/V1').filterBounds(roi).filterDate('2020-01-01', '2021-12-31') \
            .select('label').mode().clip(roi)
        try:
            geemap.ee_export_image(s1, filename=s1_p, scale=10, region=roi)
            geemap.ee_export_image(dw, filename=lc_p, scale=10, region=roi)
        except Exception as e:
            print(f"⚠️ Exception on {name}: {e}")
            if os.path.exists(s1_p): os.remove(s1_p)
            if os.path.exists(lc_p): os.remove(lc_p)

# --- THE FIX: Custom Combined Loss Wrapper ---
class CombinedLoss(torch.nn.Module):
    def __init__(self, device):
        super().__init__()
        # 1. Tversky handles the False Negatives vs False Positives
        self.tversky = smp.losses.TverskyLoss(mode='multiclass', alpha=0.3, beta=0.7)
        # 2. Weighted CrossEntropy explicitly forces attention on Barren (3.0) and Urban (1.5)
        ce_weights = torch.tensor([1.0, 1.0, 1.5, 3.0]).to(device)
        self.ce = torch.nn.CrossEntropyLoss(weight=ce_weights)

    def forward(self, outputs, masks):
        return self.tversky(outputs, masks) + self.ce(outputs, masks)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--download-only', action='store_true')
    parser.add_argument('--model', type=str, choices=['all', 'unet', 'deeplab'], default='all', help='Model to train')
    args = parser.parse_args()

    try: ee.Initialize()
    except Exception: ee.Authenticate(auth_mode='notebook'); ee.Initialize()

    raw_path, res_path = os.path.abspath('data/raw'), os.path.abspath('results')
    os.makedirs(res_path, exist_ok=True)
    
    print("🔄 Verifying datasets...")
    fetch_data_dynamic(TRAIN_REGIONS, raw_path)
    if args.download_only: return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader = get_dataloader(os.path.join(raw_path, 'images'), os.path.join(raw_path, 'labels'))
    
    models_to_train = ['unet', 'deeplab'] if args.model == 'all' else [args.model]

    for current_model in models_to_train:
        print("\n" + "="*60)
        print(f"🚀 STARTING PIPELINE FOR: {current_model.upper()} on {device}")
        print("="*60)

        if current_model == 'unet':
            model = UNetPlusPlus(n_classes=4, n_channels=3).to(device)
            save_filename = 'global_urban_final.pth'
            encoder_params = model.model.encoder.parameters()
        else:
            model = DeepLabV3Plus(n_classes=4, n_channels=3).to(device)
            save_filename = 'deeplabv3plus_final.pth'
            encoder_params = model.model.encoder.parameters()
        
        # --- THE FIX: Initialize our custom combined loss ---
        criterion = CombinedLoss(device)
        
        print(f"\n🔥 STAGE 1: Freezing EfficientNet-B4 Encoder. Warming up Decoder (10 Epochs)...")
        for param in encoder_params: param.requires_grad = False
            
        optimizer_stage1 = optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=1e-3, weight_decay=1e-2)

        for epoch in range(10):
            model.train()
            epoch_loss = 0
            for images, masks in train_loader:
                images, masks = images.to(device), masks.to(device).long()
                optimizer_stage1.zero_grad()
                outputs = model(images)
                loss = criterion(outputs, masks)
                loss.backward()
                optimizer_stage1.step()
                epoch_loss += loss.item()
                
            print(f"{current_model.upper()} Stage 1 - Epoch {epoch+1}/10 | Loss: {epoch_loss/len(train_loader):.4f}")

        print(f"\n🌊 STAGE 2: Unfreezing Encoder. Fine-Tuning full model (25 Epochs)...")
        
        if current_model == 'unet': encoder_params = model.model.encoder.parameters()
        else: encoder_params = model.model.encoder.parameters()
            
        for param in encoder_params: param.requires_grad = True
            
        optimizer_stage2 = optim.AdamW(model.parameters(), lr=1e-5, weight_decay=1e-2)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer_stage2, T_max=25)

        for epoch in range(30):
            model.train()
            epoch_loss = 0
            for images, masks in train_loader:
                images, masks = images.to(device), masks.to(device).long()
                optimizer_stage2.zero_grad()
                outputs = model(images)
                loss = criterion(outputs, masks)
                loss.backward()
                optimizer_stage2.step()
                epoch_loss += loss.item()
                
            scheduler.step()
            print(f"{current_model.upper()} Stage 2 - Epoch {epoch+1}/25 | Loss: {epoch_loss/len(train_loader):.4f} | LR: {scheduler.get_last_lr()[0]:.7f}")

        torch.save(model.state_dict(), os.path.join(res_path, save_filename))
        print(f"\n✅ {current_model.upper()} saved successfully to {save_filename}!")

    print("\n🎉 ALL MODELS TRAINED AND SAVED SUCCESSFULLY! Dashboard is ready.")

if __name__ == '__main__':
    main()