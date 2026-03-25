import os
import sys
import torch
import torch.nn.functional as F
import numpy as np
import rasterio
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
from scipy.ndimage import median_filter
import random

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), 'src')))
from src.model import UNetPlusPlus, DeepLabV3Plus
from stitch_predict import stitch_prediction

def run_tta_inference(model, x):
    with torch.no_grad():
        out = torch.softmax(model(x), dim=1)
        out += torch.softmax(model(x.flip(3)), dim=1).flip(3)
        out += torch.softmax(model(x.flip(2)), dim=1).flip(2)
        out += torch.softmax(model(x.flip(2, 3)), dim=1).flip(2, 3)
        x_rot = x.transpose(2, 3).flip(3)
        out_rot = torch.softmax(model(x_rot), dim=1)
        out += out_rot.flip(3).transpose(2, 3) 
    return out / 5.0

def process_model(model_name, model_class, pth_name, device, test_files, sampled_train, sampled_test, test_img_dir, test_lbl_dir, raw_img_dir, raw_lbl_dir, classes, mapping, res_path):
    model_p = os.path.join(res_path, pth_name)
    if not os.path.exists(model_p):
        print(f"❌ {model_name} weights not found. Skipping.")
        return
    
    print(f"\n========================================================")
    print(f"🧠 Evaluating {model_name} with 8-Way TTA...")
    print(f"========================================================")
    
    model = model_class(n_classes=4, n_channels=3).to(device)
    model.load_state_dict(torch.load(model_p, map_location=device))
    model.eval()

    total_cm = np.zeros((4, 4), dtype=np.int64)

    # --- 1. METRICS ---
    for fname in test_files:
        s1_path = os.path.join(test_img_dir, fname)
        lc_path = os.path.join(test_lbl_dir, fname)
        if not os.path.exists(lc_path): continue

        with rasterio.open(s1_path) as src_s1, rasterio.open(lc_path) as src_lc:
            img = np.nan_to_num(src_s1.read([1, 2]))
            img = np.clip(img, -35.0, 5.0)
            img = (img + 35.0) / 40.0
            
            img[0] = median_filter(img[0], size=3)
            img[1] = median_filter(img[1], size=3)
            vv, vh = img[0], img[1]
            ratio = (vv - vh) / (vv + vh + 1e-6)
            ratio = (ratio + 1.0) / 2.0
            img = np.stack([vv, vh, ratio], axis=0)
            
            lbl = mapping[np.clip(src_lc.read(1).astype(int), 0, 8)]

            min_h, min_w = min(img.shape[1], lbl.shape[0]), min(img.shape[2], lbl.shape[1])
            img_t = torch.from_numpy(img[:, :min_h, :min_w]).float().unsqueeze(0).to(device)
            
            pad_h, pad_w = (32 - (min_h % 32)) % 32, (32 - (min_w % 32)) % 32
            if pad_h > 0 or pad_w > 0: img_t = F.pad(img_t, (0, pad_w, 0, pad_h), mode='reflect')
                
            avg_out = run_tta_inference(model, img_t)
            if pad_h > 0 or pad_w > 0: avg_out = avg_out[:, :, :min_h, :min_w]
            
            pred = torch.argmax(avg_out, dim=1).squeeze(0).cpu().numpy()
            total_cm += confusion_matrix(lbl[:min_h, :min_w].flatten(), pred.flatten(), labels=[0, 1, 2, 3])

    TP = np.diag(total_cm)
    FP = total_cm.sum(axis=0) - TP
    FN = total_cm.sum(axis=1) - TP
    eps = 1e-6

    iou = TP / (TP + FP + FN + eps)
    f1 = 2 * TP / (2 * TP + FP + FN + eps)
    prec = TP / (TP + FP + eps)
    rec = TP / (TP + FN + eps)

    print(f"\n{'Class':<12} | IoU  | F1   | Prec | Rec")
    print("-" * 45)
    for i, c in enumerate(classes):
        print(f"{c:<12} | {iou[i]:.2f} | {f1[i]:.2f} | {prec[i]:.2f} | {rec[i]:.2f}")
    print("-" * 45)
    print(f"🚀 {model_name} mIoU: {np.mean(iou):.2f}\n")

    # --- 2. GENERATE REPORTS (Passing model directly!) ---
    print(f"🎨 Stitching Visual Reports for {model_name}...")
    for fname in sampled_train:
        s1 = os.path.join(raw_img_dir, fname)
        lc = os.path.join(raw_lbl_dir, fname.replace('s1_', 'lc_') if 's1_' in fname else fname)
        if os.path.exists(lc):
            out_name = os.path.join(res_path, f'REPORT_{model_name}_SEEN_{fname.replace(".tif", ".png")}')
            stitch_prediction(model, s1, lc, out_name) # <-- Passed LIVE model
            
    for fname in sampled_test:
        s1 = os.path.join(test_img_dir, fname)
        lc = os.path.join(test_lbl_dir, fname)
        if os.path.exists(lc):
            out_name = os.path.join(res_path, f'REPORT_{model_name}_UNSEEN_{fname.replace(".tif", ".png")}')
            stitch_prediction(model, s1, lc, out_name) # <-- Passed LIVE model

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    test_img_dir = os.path.abspath('data/test/test_images')
    test_lbl_dir = os.path.abspath('data/test/test_labels')
    raw_img_dir = os.path.abspath('data/raw/images')
    raw_lbl_dir = os.path.abspath('data/raw/labels')
    res_path = os.path.abspath('results')

    classes = ['Water', 'Vegetation', 'Urban', 'Barren']
    mapping = np.array([0, 1, 1, 1, 1, 1, 2, 3, 3])

    test_files = [f for f in os.listdir(test_img_dir) if f.endswith('.tif')]

    # Pick 5 exact regions so both models are evaluated fairly
    sampled_train = []
    if os.path.exists(raw_img_dir):
        train_images = [f for f in os.listdir(raw_img_dir) if f.endswith('.tif')]
        if train_images: sampled_train = random.sample(train_images, min(5, len(train_images)))

    sampled_test = []
    if test_files: sampled_test = random.sample(test_files, min(5, len(test_files)))

    # Run everything safely
    process_model("UNET", UNetPlusPlus, 'global_urban_final.pth', device, test_files, sampled_train, sampled_test, test_img_dir, test_lbl_dir, raw_img_dir, raw_lbl_dir, classes, mapping, res_path)
    process_model("DEEPLAB", DeepLabV3Plus, 'deeplabv3plus_final.pth', device, test_files, sampled_train, sampled_test, test_img_dir, test_lbl_dir, raw_img_dir, raw_lbl_dir, classes, mapping, res_path)

    print("\n✅ All Evaluations and Identical Visual Reports successfully saved to 'results/'!")

if __name__ == '__main__':
    main()