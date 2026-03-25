import torch
import numpy as np
import rasterio
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from scipy.ndimage import median_filter

def stitch_prediction(model, s1_path, lc_path, out_path, patch_size=256):
    # Dynamically pull the device from the loaded model
    device = next(model.parameters()).device
    
    cmap = ListedColormap(['#1f77b4', '#2ca02c', '#d62728', '#ff7f0e'])
    mapping = np.array([0, 1, 1, 1, 1, 1, 2, 3, 3])

    with rasterio.open(s1_path) as src_s1, rasterio.open(lc_path) as src_lc:
        img_raw = src_s1.read([1, 2])
        img_raw = np.nan_to_num(img_raw)
        img_raw = np.clip(img_raw, -35.0, 5.0)
        img_raw = (img_raw + 35.0) / 40.0
        
        # --- 3-Channel SAR-NDI Upgrade ---
        img_raw[0] = median_filter(img_raw[0], size=3)
        img_raw[1] = median_filter(img_raw[1], size=3)
        vv_orig, vh = img_raw[0], img_raw[1]
        ratio = (vv_orig - vh) / (vv_orig + vh + 1e-6)
        ratio = (ratio + 1.0) / 2.0
        img = np.stack([vv_orig, vh, ratio], axis=0)
        
        lbl = src_lc.read(1).astype(int)
        lbl = np.clip(lbl, 0, 8)
        lbl = mapping[lbl]

        # Crop to the minimum overlap
        min_h, min_w = min(img.shape[1], lbl.shape[0]), min(img.shape[2], lbl.shape[1])
        img = img[:, :min_h, :min_w]
        lbl = lbl[:min_h, :min_w]
        vv = vv_orig[:min_h, :min_w]

        # --- THE FIX: Pad tiny images to be at least patch_size ---
        pad_h = max(0, patch_size - min_h)
        pad_w = max(0, patch_size - min_w)
        
        if pad_h > 0 or pad_w > 0:
            img = np.pad(img, ((0,0), (0, pad_h), (0, pad_w)), mode='reflect')
            
        img_h, img_w = img.shape[1], img.shape[2]

        output_accum = torch.zeros((4, img_h, img_w), device=device)
        count_accum = torch.zeros((1, img_h, img_w), device=device)
        
        stride = 64  
        w_1d = np.concatenate([np.linspace(0.1, 1.0, 128), np.linspace(1.0, 0.1, 128)])
        window_2d = torch.from_numpy(w_1d[:, None] * w_1d[None, :]).float().to(device)
        
        for y in range(0, img_h, stride):
            for x in range(0, img_w, stride):
                y1, y2 = y, min(y + patch_size, img_h)
                x1, x2 = x, min(x + patch_size, img_w)
                
                # Snap to edges to guarantee exactly 256x256 patch extraction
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

        # --- THE FIX: Crop the prediction back to the original tiny size ---
        pred = pred[:min_h, :min_w]

        # Generate the Visual Report
        fig, axes = plt.subplots(1, 4, figsize=(24, 6))
        axes[0].imshow(vv, cmap='gray'); axes[0].set_title('Satellite Radar (VV Despeckled)'); axes[0].axis('off')
        axes[1].imshow(lbl, cmap=cmap, vmin=0, vmax=3); axes[1].set_title('Ground Truth (Dynamic World)'); axes[1].axis('off')
        axes[2].imshow(pred, cmap=cmap, vmin=0, vmax=3); axes[2].set_title('Model Prediction'); axes[2].axis('off')
        axes[3].imshow(vv, cmap='gray'); axes[3].imshow(pred, cmap=cmap, vmin=0, vmax=3, alpha=0.4); axes[3].set_title('Full Map Overlay'); axes[3].axis('off')
        
        plt.tight_layout()
        fig.savefig(out_path, dpi=150, bbox_inches='tight', facecolor='white')
        plt.close(fig)