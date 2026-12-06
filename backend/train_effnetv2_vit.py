"""
================================================================================
Breast Cancer Histopathology Classification (BreaKHis) with Morphological
U-Net ADA-GAN and Hybrid EfficientNetV2 - Vision Transformer (EffNetV2-ViT)
================================================================================
Pipeline:
1. Dynamic Dataset Discovery & Metadata Parsing (Specimen/Patient ID, Magnification, Binary Class)
2. Specimen-Level Stratified Train/Val/Test Split (Zero Patient Leakage)
3. Color-Preserving CLAHE Preprocessing (LAB Color Space)
4. Training-Only Minority Balancing via Morphological U-Net ADA-GAN
   (Adaptive Discriminator Augmentation inspired by Karras et al., arXiv:2006.06676;
   this is a U-Net/residual conditional generator-discriminator GAN, not StyleGAN2)
5. Synthetic Dataset Packaging & Metadata Export (.zip + .csv; train split only)
6. Hybrid EffNetV2-ViT Classifier Architecture (Hayat et al., IEEE Access 2024)
7. Mixed-Precision (AMP) Training with AdamW & Cosine Annealing LR
8. Clinical Evaluation & Benchmarks: Accuracy, Sensitivity, Specificity, MCC, Cohen's Kappa, ROC-AUC
9. Grad-CAM Interpretability & Saliency Map Generation (Paper Figure 6)
================================================================================
"""

import os
import re
import sys
import glob
import math
import random
import shutil
import zipfile
import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image
from tqdm.auto import tqdm

from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
    precision_recall_curve,
    average_precision_score,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    matthews_corrcoef,
    cohen_kappa_score
)

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
from torch.amp import GradScaler, autocast

# --- PyTorch Python 3.13 Namespace Healing Check ---
for mod_name, mod in list(sys.modules.items()):
    if mod_name.startswith("torch") and hasattr(mod, "__dict__"):
        if "torch" in mod.__dict__:
            mod.__dict__["torch"] = torch

# ==============================================================================
# 1. Reproducibility & Device Configuration
# ==============================================================================
SEED = 42

def seed_everything(seed=42):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

seed_everything(SEED)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Device: {device} | Accelerator: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")

# ==============================================================================
# 2. Dynamic Dataset Discovery & Metadata Parsing
# ==============================================================================
def find_breakhis_root(custom_path=None):
    if custom_path and os.path.exists(custom_path):
        return custom_path
        
    candidate_paths = [
        "/kaggle/input/breakhis/BreaKHis_v1/BreaKHis_v1/histology_slides/breast",
        "/kaggle/input/breast-cancer-histopathological-database-breakhis/BreaKHis_v1/BreaKHis_v1/histology_slides/breast",
        "/kaggle/input/breakhis/BreaKHis_v1",
        "/kaggle/input/breast-cancer-histopathological-database-breakhis",
        "/kaggle/input/breakhis",
        "./BreaKHis_v1",
        "./data/breakhis",
        "."
    ]
    for p in candidate_paths:
        if os.path.exists(p):
            png_matches = glob.glob(f"{p}/**/*.png", recursive=True)
            if len(png_matches) > 100:
                print(f"Found BreaKHis root at: {p} ({len(png_matches)} images)")
                return p
    raise FileNotFoundError("BreaKHis dataset not found. Please specify data directory.")

def parse_metadata(root_dir):
    pattern = re.compile(r"SOB_([BM])_([A-Za-z]+)-(\d+)-([A-Za-z0-9]+)-(\d+)-(\d+)\.png")
    data_records = []
    all_image_paths = glob.glob(f"{root_dir}/**/*.png", recursive=True)

    for path in all_image_paths:
        filename = os.path.basename(path)
        match = pattern.search(filename)
        if match:
            class_char, subtype_abbr, year, slide_id, mag, seq = match.groups()
            binary_class = "benign" if class_char == "B" else "malignant"
            patient_id = f"SOB_{class_char}_{subtype_abbr}-{year}-{slide_id}"
            data_records.append({
                "filepath": path,
                "filename": filename,
                "patient_id": patient_id,
                "binary_class": binary_class,
                "label": 0 if binary_class == "benign" else 1,
                "subtype": subtype_abbr,
                "magnification": f"{mag}X"
            })
        else:
            lower_path = path.lower()
            if "benign" in lower_path:
                binary_class, label = "benign", 0
            elif "malignant" in lower_path:
                binary_class, label = "malignant", 1
            else:
                continue
            parts = Path(path).parts
            patient_id = parts[-3] if len(parts) >= 3 else parts[-2]
            data_records.append({
                "filepath": path,
                "filename": filename,
                "patient_id": patient_id,
                "binary_class": binary_class,
                "label": label,
                "subtype": "unknown",
                "magnification": "unknown"
            })

    df = pd.DataFrame(data_records)
    print(f"Total parsed images: {len(df):,} | Unique patients: {df['patient_id'].nunique()}")
    print("Class distribution:\n", df["binary_class"].value_counts())
    return df

# ==============================================================================
# 3. Specimen-Level Stratified Train / Val / Test Split (Zero Patient Leakage)
# ==============================================================================
def create_specimen_level_split(df):
    patient_df = df.groupby("patient_id").agg({
        "binary_class": "first",
        "label": "first",
        "filepath": "count"
    }).rename(columns={"filepath": "image_count"}).reset_index()

    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    train_idx, temp_idx = next(sgkf.split(patient_df, patient_df["label"], groups=patient_df["patient_id"]))
    train_patients = set(patient_df.iloc[train_idx]["patient_id"])
    temp_patients_df = patient_df.iloc[temp_idx].reset_index(drop=True)

    sgkf_sub = StratifiedGroupKFold(n_splits=2, shuffle=True, random_state=SEED)
    val_sub_idx, test_sub_idx = next(sgkf_sub.split(temp_patients_df, temp_patients_df["label"], groups=temp_patients_df["patient_id"]))

    val_patients = set(temp_patients_df.iloc[val_sub_idx]["patient_id"])
    test_patients = set(temp_patients_df.iloc[test_sub_idx]["patient_id"])

    def assign_split(pid):
        if pid in train_patients:
            return "train"
        elif pid in val_patients:
            return "val"
        else:
            return "test"

    df["split"] = df["patient_id"].apply(assign_split)

    # Verification of zero leakage
    train_set = set(df[df["split"] == "train"]["patient_id"])
    val_set = set(df[df["split"] == "val"]["patient_id"])
    test_set = set(df[df["split"] == "test"]["patient_id"])

    assert len(train_set.intersection(val_set)) == 0, "LEAKAGE: Train & Val share patients!"
    assert len(train_set.intersection(test_set)) == 0, "LEAKAGE: Train & Test share patients!"
    assert len(val_set.intersection(test_set)) == 0, "LEAKAGE: Val & Test share patients!"

    print("\nSpecimen-Level Split Verification (Images):")
    print(df.groupby(["split", "binary_class"])["filepath"].count().unstack())
    return df

# ==============================================================================
# 4. Color-Preserving CLAHE Image Preprocessing (LAB Color Space)
# ==============================================================================
def apply_clahe_lab(image_rgb, clip_limit=2.0, tile_grid_size=(8, 8)):
    """
    Applies CLAHE on the L (Luminance) channel in LAB color space.
    Enhances micro-contrast while preserving H&E (Hematoxylin & Eosin) stain hue.
    """
    lab = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    l_clahe = clahe.apply(l)
    lab_clahe = cv2.merge((l_clahe, a, b))
    return cv2.cvtColor(lab_clahe, cv2.COLOR_LAB2RGB)

# ==============================================================================
# 5. Morphological U-Net GAN with Adaptive Discriminator Augmentation (ADA-GAN)
#    Note: Uses ADA heuristic (arXiv:2006.06676) with a residual U-Net generator
#    and spectral-norm CNN discriminator (not StyleGAN2). Synthetic images are
#    generated from and added strictly to the training split only.
# ==============================================================================
class AdaptiveAugmentPipe(nn.Module):
    def __init__(self, target_heuristic=0.6, p_step=0.01):
        super().__init__()
        self.p = 0.0
        self.target = target_heuristic
        self.p_step = p_step

    def update_p(self, real_logits):
        r_t = torch.sign(real_logits).mean().item()
        if r_t > self.target:
            self.p = min(1.0, self.p + self.p_step)
        else:
            self.p = max(0.0, self.p - self.p_step)
        return r_t, self.p

    def forward(self, x):
        if self.p <= 0.001:
            return x
        batch_size = x.shape[0]
        if random.random() < self.p:
            if random.random() < 0.5:
                x = torch.flip(x, dims=[3])  # H-flip
            if random.random() < 0.5:
                x = torch.flip(x, dims=[2])  # V-flip
        if random.random() < self.p:
            k = random.choice([1, 2, 3])
            x = torch.rot90(x, k=k, dims=[2, 3])
        if random.random() < self.p:
            max_shift = max(1, int(0.12 * x.size(-1)))
            sx = random.randint(-max_shift, max_shift)
            sy = random.randint(-max_shift, max_shift)
            x = torch.roll(x, shifts=(sy, sx), dims=(2, 3))
        if random.random() < self.p:
            scale = 1.0 + (torch.rand(batch_size, 1, 1, 1, device=x.device) - 0.5) * 0.3
            x = x * scale
        return x

class MorphologicalHistologyGenerator(nn.Module):
    def __init__(self, in_channels=3, z_dim=64):
        super().__init__()
        self.z_dim = z_dim
        self.enc1 = nn.Sequential(
            nn.Conv2d(in_channels, 64, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True)
        )
        self.enc2 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True)
        )
        self.enc3 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2, inplace=True)
        )
        self.z_proj = nn.Linear(z_dim, 256 * 16 * 16)
        self.res1 = nn.Sequential(
            nn.Conv2d(512, 512, 3, 1, 1),
            nn.BatchNorm2d(512),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(512, 512, 3, 1, 1),
            nn.BatchNorm2d(512)
        )
        self.dec1 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='nearest'),
            nn.Conv2d(512, 256, 3, 1, 1),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2, inplace=True)
        )
        self.dec2 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='nearest'),
            nn.Conv2d(256 + 128, 128, 3, 1, 1),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True)
        )
        self.dec3 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='nearest'),
            nn.Conv2d(128 + 64, 64, 3, 1, 1),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.2, inplace=True)
        )
        self.out_conv = nn.Sequential(
            nn.Conv2d(64, 3, 3, 1, 1),
            nn.Tanh()
        )

    def forward(self, x, z):
        e1 = self.enc1(x)
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)
        z_feat = self.z_proj(z).view(-1, 256, 16, 16)
        h = torch.cat([e3, z_feat], dim=1)
        h = F.leaky_relu(h + self.res1(h), 0.2)
        d1 = self.dec1(h)
        d2 = self.dec2(torch.cat([d1, e2], dim=1))
        d3 = self.dec3(torch.cat([d2, e1], dim=1))
        return self.out_conv(d3)

class HistologyADADiscriminator(nn.Module):
    def __init__(self, in_channels=3):
        super().__init__()
        def block(in_f, out_f, normalize=True):
            layers = [nn.utils.spectral_norm(nn.Conv2d(in_f, out_f, 4, 2, 1))]
            if normalize:
                layers.append(nn.BatchNorm2d(out_f))
            layers.append(nn.LeakyReLU(0.2, inplace=True))
            return layers

        self.net = nn.Sequential(
            *block(in_channels, 64, normalize=False),
            *block(64, 128),
            *block(128, 256),
            *block(256, 512),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.utils.spectral_norm(nn.Linear(512, 1))
        )

    def forward(self, x):
        return self.net(x)

# ==============================================================================
# 6. Minority Dataset & Synthesis Pipeline
# ==============================================================================
class BenignHistologyTrainDataset(Dataset):
    def __init__(self, paths, img_size=128):
        self.paths = paths
        self.img_size = img_size
        self.norm = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
        ])

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        img = cv2.imread(self.paths[idx])
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = apply_clahe_lab(img)
        img = cv2.resize(img, (self.img_size, self.img_size), interpolation=cv2.INTER_AREA)
        return self.norm(img)

def train_ada_gan(df, output_dir, gan_epochs=30, z_dim=64):
    benign_train_paths = df[(df["split"] == "train") & (df["binary_class"] == "benign")]["filepath"].tolist()
    malignant_train_count = len(df[(df["split"] == "train") & (df["binary_class"] == "malignant")])
    needed_synthetic_count = malignant_train_count - len(benign_train_paths)

    print(f"\nTraining ADA-GAN: Train Malignant = {malignant_train_count}, Train Benign = {len(benign_train_paths)}")
    print(f"Synthetic Benign images required for parity: {needed_synthetic_count}")

    gan_loader = DataLoader(
        BenignHistologyTrainDataset(benign_train_paths, img_size=128),
        batch_size=32,
        shuffle=True,
        num_workers=0,
        drop_last=True
    )

    generator = MorphologicalHistologyGenerator(z_dim=z_dim).to(device)
    discriminator = HistologyADADiscriminator().to(device)
    ada_pipe = AdaptiveAugmentPipe(target_heuristic=0.6, p_step=0.005).to(device)

    opt_g = torch.optim.Adam(generator.parameters(), lr=0.0002, betas=(0.5, 0.999))
    opt_d = torch.optim.Adam(discriminator.parameters(), lr=0.0001, betas=(0.5, 0.999))
    l1_loss_fn = nn.L1Loss()
    bce_loss_fn = nn.BCEWithLogitsLoss()

    generator.train()
    discriminator.train()

    for epoch in range(1, gan_epochs + 1):
        d_losses, g_losses, p_history, rt_history = [], [], [], []
        pbar = tqdm(gan_loader, desc=f"ADA-GAN Epoch {epoch:02d}/{gan_epochs}", leave=False)
        for real_imgs in pbar:
            real_imgs = real_imgs.to(device)
            b_size = real_imgs.size(0)

            # 1. Train Discriminator
            opt_d.zero_grad()
            real_aug = ada_pipe(real_imgs)
            d_real_out = discriminator(real_aug)
            loss_d_real = bce_loss_fn(d_real_out, torch.ones_like(d_real_out) * 0.9)

            z = torch.randn(b_size, z_dim, device=device)
            fake_imgs = generator(real_imgs, z)
            fake_aug = ada_pipe(fake_imgs.detach())
            d_fake_out = discriminator(fake_aug)
            loss_d_fake = bce_loss_fn(d_fake_out, torch.zeros_like(d_fake_out))

            loss_d = (loss_d_real + loss_d_fake) * 0.5
            loss_d.backward()
            opt_d.step()

            r_t, current_p = ada_pipe.update_p(d_real_out.detach())

            # 2. Train Generator
            opt_g.zero_grad()
            fake_aug_for_g = ada_pipe(fake_imgs)
            d_fake_g = discriminator(fake_aug_for_g)
            loss_g_adv = bce_loss_fn(d_fake_g, torch.ones_like(d_fake_g))
            loss_g_struct = l1_loss_fn(fake_imgs, real_imgs)

            loss_g = loss_g_adv * 0.3 + loss_g_struct * 0.7
            loss_g.backward()
            opt_g.step()

            d_losses.append(loss_d.item())
            g_losses.append(loss_g.item())
            p_history.append(current_p)
            rt_history.append(r_t)

            pbar.set_postfix({"Loss D": f"{loss_d.item():.3f}", "Loss G": f"{loss_g.item():.3f}", "ADA p": f"{current_p:.3f}"})

        print(f"✔ ADA Epoch {epoch:02d}/{gan_epochs} | Loss D: {np.mean(d_losses):.4f} | Loss G: {np.mean(g_losses):.4f} | ADA p: {np.mean(p_history):.3f}")

    # Generate Synthetic Dataset
    synth_dir = Path(output_dir) / "synthetic_benign"
    if synth_dir.exists():
        shutil.rmtree(synth_dir)
    synth_dir.mkdir(parents=True, exist_ok=True)

    generator.eval()
    synthetic_records = []
    generated_so_far = 0

    benign_cycle_loader = DataLoader(
        BenignHistologyTrainDataset(benign_train_paths, img_size=128),
        batch_size=32,
        shuffle=True,
        num_workers=0
    )

    print(f"\nSynthesizing {needed_synthetic_count} benign images...")
    with torch.no_grad():
        while generated_so_far < needed_synthetic_count:
            for real_batch in benign_cycle_loader:
                if generated_so_far >= needed_synthetic_count:
                    break
                real_batch = real_batch.to(device)
                b_size = real_batch.size(0)
                z = torch.randn(b_size, z_dim, device=device) * 1.2
                fake_batch = generator(real_batch, z).cpu()
                fake_batch = ((fake_batch * 0.5 + 0.5) * 255).clamp(0, 255).permute(0, 2, 3, 1).numpy().astype(np.uint8)

                for i in range(min(b_size, needed_synthetic_count - generated_so_far)):
                    out_path = str(synth_dir / f"synth_benign_{generated_so_far:05d}.png")
                    cv2.imwrite(out_path, cv2.cvtColor(fake_batch[i], cv2.COLOR_RGB2BGR))
                    synthetic_records.append({
                        "filepath": out_path,
                        "filename": os.path.basename(out_path),
                        "patient_id": f"SYNTH_PATIENT_{generated_so_far // 25:03d}",
                        "binary_class": "benign",
                        "label": 0,
                        "subtype": "synthetic",
                        "magnification": "synthetic",
                        "split": "train"
                    })
                    generated_so_far += 1

    synth_df = pd.DataFrame(synthetic_records)
    train_df = pd.concat([df[df["split"] == "train"], synth_df], ignore_index=True)
    val_df = df[df["split"] == "val"].reset_index(drop=True)
    test_df = df[df["split"] == "test"].reset_index(drop=True)

    # Synthetic samples are strictly restricted to train_df (split="train");
    # val_df and test_df contain only real held-out patient specimens.
    assert (val_df["subtype"] != "synthetic").all(), "Synthetic images must not appear in validation set!"
    assert (test_df["subtype"] != "synthetic").all(), "Synthetic images must not appear in test set!"

    print(f"\nBalanced Dataset Status:")
    print(f"Train Benign: {(train_df['label'] == 0).sum()} (Real: {len(benign_train_paths)}, Synthetic: {len(synth_df)})")
    print(f"Train Malignant: {(train_df['label'] == 1).sum()}")
    print(f"Val: {len(val_df)} | Test: {len(test_df)}")

    # Package synthetic dataset into ZIP file with metadata CSV
    package_synthetic_dataset(synth_dir, output_dir, synth_df)

    return train_df, val_df, test_df

def package_synthetic_dataset(synth_dir, output_dir, synth_df):
    """
    Compresses synthetic images and metadata CSV into a portable ZIP archive.
    """
    zip_path = os.path.join(output_dir, "synthetic_breakhis_benign.zip")
    csv_path = os.path.join(output_dir, "synthetic_metadata.csv")
    synth_df.to_csv(csv_path, index=False)

    synth_files = glob.glob(os.path.join(str(synth_dir), "*.png"))
    if len(synth_files) > 0:
        with zipfile.ZipFile(zip_path, 'w', compression=zipfile.ZIP_DEFLATED) as zipf:
            zipf.write(csv_path, arcname="synthetic_metadata.csv")
            for f in synth_files:
                zipf.write(f, arcname=os.path.join("synthetic_benign", os.path.basename(f)))
        print(f"📦 Synthetic dataset successfully packaged into: {zip_path}")

# ==============================================================================
# 7. Hybrid EfficientNetV2 - Vision Transformer Architecture (EffNetV2-ViT)
#    Proposed by Hayat et al. (IEEE Access, 2024)
# ==============================================================================
class PatchEmbedding(nn.Module):
    """
    Projects 2D feature map from CNN backbone into 1D token sequence.
    (Hayat et al., Section II-B & Figure 2)
    """
    def __init__(self, in_channels=1280, embed_dim=256):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Conv2d(in_channels, embed_dim, kernel_size=1),
            nn.BatchNorm2d(embed_dim),
            nn.GELU()
        )

    def forward(self, x):
        # x: (B, C, H, W)
        x = self.proj(x)                  # (B, D, H, W)
        x = x.flatten(2).transpose(1, 2)  # (B, H*W, D)
        return x

class EffNetV2_ViT_Hybrid(nn.Module):
    """
    Hybrid Deep Learning EfficientNetV2 and Vision Transformer (EffNetV2-ViT)
    Proposed by Hayat et al. (IEEE Access, 2024) for Breast Cancer Classification.
    """
    def __init__(self, num_classes=2, embed_dim=256, num_heads=8, num_layers=4, mlp_dim=512, dropout=0.25):
        super().__init__()
        
        # 1. Robust EfficientNetV2 Feature Extractor Loading
        effnet_loaded = False
        
        # Attempt A: Modern torchvision string syntax (torchvision >= 0.13)
        try:
            effnet = models.efficientnet_v2_s(weights="DEFAULT")
            self.backbone = effnet.features
            in_channels = 1280
            effnet_loaded = True
        except Exception:
            pass

        # Attempt B: Exact torchvision enum with underscore (EfficientNet_V2_S_Weights)
        if not effnet_loaded:
            try:
                weights = getattr(models, "EfficientNet_V2_S_Weights", None)
                if weights is not None:
                    effnet = models.efficientnet_v2_s(weights=weights.DEFAULT)
                else:
                    effnet = models.efficientnet_v2_s(pretrained=True)
                self.backbone = effnet.features
                in_channels = 1280
                effnet_loaded = True
            except Exception:
                pass

        # Attempt C: Timm fallback
        if not effnet_loaded:
            try:
                import timm
                effnet = timm.create_model("efficientnetv2_s", pretrained=True, features_only=True)
                self.backbone = effnet
                in_channels = effnet.feature_info[-1]['num_chs']
                self.use_timm = True
                effnet_loaded = True
            except Exception:
                # Attempt D: Fallback to efficientnet_b0 if v2 is unavailable
                effnet = models.efficientnet_b0(pretrained=True)
                self.backbone = effnet.features
                in_channels = 1280
                effnet_loaded = True

        self.is_timm = getattr(self, 'use_timm', False)

        # 2. Patch Projection to Transformer Embedding Dimension D
        self.patch_embed = PatchEmbedding(in_channels=in_channels, embed_dim=embed_dim)

        # 3. Learnable [CLS] Token & 1D Position Embedding (up to 100 spatial patches)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.randn(1, 100, embed_dim) * 0.02)
        self.pos_drop = nn.Dropout(p=dropout)

        # 4. Standard Transformer Encoder (Multi-Head Self-Attention + MLP)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=mlp_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(embed_dim)

        # 5. MLP Classification Head (Hayat et al., Section II-B & Figure 2)
        self.head = nn.Sequential(
            nn.Linear(embed_dim, 128),
            nn.GELU(),
            nn.Dropout(p=dropout),
            nn.Linear(128, num_classes)
        )

        # Initialization
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.xavier_uniform_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, x):
        # 1. Feature extraction through CNN backbone
        if getattr(self, 'is_timm', False):
            feat = self.backbone(x)[-1]  # (B, C, H, W)
        else:
            feat = self.backbone(x)      # (B, 1280, 7, 7) for 224x224 input

        # 2. Linear projection to tokens: (B, N_patches, D)
        tokens = self.patch_embed(feat)
        B, N, D = tokens.shape

        # 3. Prepend [CLS] token: (B, 1 + N, D)
        cls_tokens = self.cls_token.expand(B, -1, -1)
        x = torch.cat((cls_tokens, tokens), dim=1)

        # 4. Add Position Embeddings
        x = x + self.pos_embed[:, : (N + 1), :]
        x = self.pos_drop(x)

        # 5. Transformer Self-Attention Layers
        x = self.transformer(x)
        x = self.norm(x)

        # 6. Extract [CLS] token representation (index 0)
        cls_out = x[:, 0]

        # 7. Classification Logits: (B, 2)
        logits = self.head(cls_out)
        return logits

# ==============================================================================
# 8. Classification Dataset & Transforms
# ==============================================================================
class HistopathologyDataset(Dataset):
    def __init__(self, dataframe, transform=None):
        self.df = dataframe.reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_path = row["filepath"]
        img = cv2.imread(img_path)
        if img is None:
            img = np.zeros((224, 224, 3), dtype=np.uint8)
        else:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            if "synthetic" not in str(img_path):
                img = apply_clahe_lab(img)
        img = Image.fromarray(img)
        if self.transform:
            img = self.transform(img)
        return img, torch.tensor(row["label"], dtype=torch.long), row["patient_id"]

# ==============================================================================
# 9. Grad-CAM Interpretability Engine (Paper Figure 6)
# ==============================================================================
class EffNetV2_GradCAM:
    def __init__(self, model):
        self.model = model
        self.gradient = None
        self.activation = None

        # Hook into the last convolutional feature stage of the backbone
        if hasattr(self.model, 'backbone') and isinstance(self.model.backbone, nn.Sequential):
            target_layer = self.model.backbone[-1]
        elif hasattr(self.model, 'backbone') and hasattr(self.model.backbone, 'features'):
            target_layer = self.model.backbone.features[-1]
        else:
            target_layer = list(self.model.backbone.children())[-1]

        target_layer.register_forward_hook(self._forward_hook)
        target_layer.register_full_backward_hook(self._backward_hook)

    def _forward_hook(self, module, input, output):
        self.activation = output

    def _backward_hook(self, module, grad_input, grad_output):
        self.gradient = grad_output[0]

    def generate(self, input_tensor, target_class):
        self.model.zero_grad()
        output = self.model(input_tensor)
        score = output[0, target_class]
        score.backward()

        weights = torch.mean(self.gradient, dim=(2, 3), keepdim=True)
        cam = torch.sum(weights * self.activation, dim=1, keepdim=True)
        cam = torch.relu(cam)
        cam = cam - cam.min()
        cam = cam / (cam.max() + 1e-8)
        return cam.squeeze().detach().cpu().numpy()

# ==============================================================================
# 10. Main Pipeline Routine: Training, Evaluation & Interpretability
# ==============================================================================
def main():
    parser = argparse.ArgumentParser(description="BreaKHis Binary Classification with EffNetV2-ViT & ADA-GAN")
    parser.add_argument("--data_dir", type=str, default=None, help="Root folder of BreaKHis dataset")
    parser.add_argument("--output_dir", type=str, default="./output", help="Output directory for checkpoints and plots")
    parser.add_argument("--gan_epochs", type=int, default=30, help="Epochs for Morphological ADA-GAN")
    parser.add_argument("--clf_epochs", type=int, default=12, help="Epochs for EffNetV2-ViT classifier")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size for training")
    parser.add_argument("--lr", type=float, default=2e-4, help="Learning rate for AdamW")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    root_dir = find_breakhis_root(args.data_dir)
    raw_df = parse_metadata(root_dir)
    df_split = create_specimen_level_split(raw_df)

    # 1. Balance training set with ADA synthetic generation
    train_df, val_df, test_df = train_ada_gan(df_split, args.output_dir, gan_epochs=args.gan_epochs)

    # 2. Data Transforms (224x224 for EffNetV2-ViT)
    norm_mean = [0.485, 0.456, 0.406]
    norm_std = [0.229, 0.224, 0.225]

    train_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.5),
        transforms.RandomRotation(degrees=20),
        transforms.ColorJitter(brightness=0.1, contrast=0.1),
        transforms.ToTensor(),
        transforms.Normalize(norm_mean, norm_std)
    ])
    eval_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(norm_mean, norm_std)
    ])

    train_loader = DataLoader(HistopathologyDataset(train_df, train_tf), batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(HistopathologyDataset(val_df, eval_tf), batch_size=args.batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(HistopathologyDataset(test_df, eval_tf), batch_size=args.batch_size, shuffle=False, num_workers=0)

    # 3. Model Architecture & Optimization Setup
    classifier = EffNetV2_ViT_Hybrid(
        num_classes=2,
        embed_dim=256,
        num_heads=8,
        num_layers=4,
        mlp_dim=512,
        dropout=0.25
    ).to(device)

    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.05)
    optimizer = torch.optim.AdamW(
        classifier.parameters(),
        lr=args.lr,
        betas=(0.9, 0.999),
        weight_decay=1e-4
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.clf_epochs, eta_min=1e-6)
    scaler = GradScaler()

    best_val_f1 = 0.0
    checkpoint_path = os.path.join(args.output_dir, "effnetv2_vit_binary_best.pth")
    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": [], "val_f1": []}

    print("\n🚀 Training Binary EffNetV2-ViT on Balanced BreaKHis Dataset...")
    for epoch in range(1, args.clf_epochs + 1):
        classifier.train()
        running_train_loss = 0.0
        correct_train = 0
        total_train = 0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch:02d}/{args.clf_epochs} [Train]", leave=False)
        for images, labels, _ in pbar:
            images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)

            with autocast(device_type="cuda" if torch.cuda.is_available() else "cpu"):
                outputs = classifier(images)
                loss = loss_fn(outputs, labels)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(classifier.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()

            running_train_loss += loss.item() * images.size(0)
            _, preds = torch.max(outputs, 1)
            correct_train += (preds == labels).sum().item()
            total_train += labels.size(0)

            pbar.set_postfix({"loss": f"{loss.item():.4f}", "acc": f"{(correct_train/total_train)*100:.1f}%"})

        epoch_train_loss = running_train_loss / total_train
        epoch_train_acc = (correct_train / total_train) * 100.0
        scheduler.step()

        # Validation Phase
        classifier.eval()
        running_val_loss = 0.0
        val_preds, val_targets = [], []

        with torch.no_grad():
            for images, labels, _ in val_loader:
                images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)
                with autocast(device_type="cuda" if torch.cuda.is_available() else "cpu"):
                    outputs = classifier(images)
                    loss = loss_fn(outputs, labels)

                running_val_loss += loss.item() * images.size(0)
                _, preds = torch.max(outputs, 1)
                val_preds.extend(preds.cpu().numpy())
                val_targets.extend(labels.cpu().numpy())

        epoch_val_loss = running_val_loss / len(val_targets)
        epoch_val_acc = accuracy_score(val_targets, val_preds) * 100.0
        epoch_val_f1 = f1_score(val_targets, val_preds, average="binary")

        history["train_loss"].append(epoch_train_loss)
        history["train_acc"].append(epoch_train_acc)
        history["val_loss"].append(epoch_val_loss)
        history["val_acc"].append(epoch_val_acc)
        history["val_f1"].append(epoch_val_f1)

        print(f"✓ Epoch {epoch:02d}/{args.clf_epochs} | Train Loss: {epoch_train_loss:.4f} | Train Acc: {epoch_train_acc:.2f}% | "
              f"Val Loss: {epoch_val_loss:.4f} | Val Acc: {epoch_val_acc:.2f}% | Val F1: {epoch_val_f1:.4f}")

        if epoch_val_f1 > best_val_f1:
            best_val_f1 = epoch_val_f1
            torch.save(classifier.state_dict(), checkpoint_path)
            print(f"  ⭐ Saved New Best Checkpoint! (Val Acc: {epoch_val_acc:.2f}%, Val F1: {best_val_f1:.4f})")

    # 4. Final Comprehensive Clinical Evaluation on Test Set
    print("\n🔍 Evaluating Best Model on Held-out Test Set...")
    classifier.load_state_dict(torch.load(checkpoint_path, map_location=device))
    classifier.eval()

    test_probs, test_preds, test_targets, test_pids = [], [], [], []
    with torch.no_grad():
        for images, labels, pids in test_loader:
            images = images.to(device, non_blocking=True)
            with autocast(device_type="cuda" if torch.cuda.is_available() else "cpu"):
                outputs = classifier(images)
            probs = F.softmax(outputs, dim=1)[:, 1]
            _, preds = torch.max(outputs, 1)

            test_probs.extend(probs.cpu().numpy())
            test_preds.extend(preds.cpu().numpy())
            test_targets.extend(labels.numpy())
            test_pids.extend(pids)

    test_probs = np.array(test_probs)
    test_preds = np.array(test_preds)
    test_targets = np.array(test_targets)

    # Compute Confusion Matrix and Clinical Metrics
    cm = confusion_matrix(test_targets, test_preds)
    tn, fp, fn, tp = cm.ravel()

    img_acc = accuracy_score(test_targets, test_preds)
    img_sens = tp / (tp + fn) if (tp + fn) > 0 else 0.0 # Sensitivity / Recall
    img_spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0 # Specificity
    img_prec = precision_score(test_targets, test_preds, zero_division=0)
    img_f1 = f1_score(test_targets, test_preds, zero_division=0)
    img_mcc = matthews_corrcoef(test_targets, test_preds)
    img_kappa = cohen_kappa_score(test_targets, test_preds)
    img_auc = roc_auc_score(test_targets, test_probs)
    img_pr_auc = average_precision_score(test_targets, test_probs)

    print("\n" + "=" * 70)
    print("🩺 CLINICAL HISTOPATHOLOGY TEST EVALUATION SUMMARY")
    print("=" * 70)
    print(f"  • Overall Accuracy                    : {img_acc * 100:.2f}%")
    print(f"  • Sensitivity / Recall (Malignant)   : {img_sens * 100:.2f}%")
    print(f"  • Specificity (Benign)                : {img_spec * 100:.2f}%")
    print(f"  • Precision (Positive Predictive Val) : {img_prec * 100:.2f}%")
    print(f"  • F1-Score                            : {img_f1:.4f}")
    print(f"  • Matthews Correlation Coeff (MCC)    : {img_mcc:.4f}  (Paper benchmark)")
    print(f"  • Cohen's Kappa (κ)                   : {img_kappa:.4f}  (Paper benchmark)")
    print(f"  • Area Under ROC Curve (ROC-AUC)      : {img_auc:.4f}")
    print(f"  • Precision-Recall AUC (PR-AUC)       : {img_pr_auc:.4f}")
    print("=" * 70)
    print("\n=== Detailed Classification Report ===")
    print(classification_report(test_targets, test_preds, target_names=["Benign (0)", "Malignant (1)"], digits=4))

    # Patient-Level Clinical Aggregation (Zero Leakage Voting)
    patient_df = pd.DataFrame({"patient_id": test_pids, "prob_malignant": test_probs, "true_label": test_targets})
    pat_grouped = patient_df.groupby("patient_id").agg({"prob_malignant": "mean", "true_label": "first"}).reset_index()
    pat_grouped["pred_label"] = (pat_grouped["prob_malignant"] >= 0.5).astype(int)

    pat_acc = accuracy_score(pat_grouped["true_label"], pat_grouped["pred_label"])
    pat_auc = roc_auc_score(pat_grouped["true_label"], pat_grouped["prob_malignant"])

    print("=" * 70)
    print("            PATIENT-LEVEL CLINICAL PERFORMANCE")
    print("=" * 70)
    print(f"  • Evaluated Patients : {len(pat_grouped)}")
    print(f"  • Patient Accuracy   : {pat_acc * 100:.2f}%")
    print(f"  • Patient ROC-AUC    : {pat_auc:.4f}")
    print("=" * 70)

    # 5. Save Clinical Evaluation Dashboard Plot
    plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    fig.suptitle("EffNetV2-ViT Binary Classification Clinical Dashboard", fontsize=16, fontweight='bold', y=0.98)

    # Panel A: Normalized Confusion Matrix
    cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    sns.heatmap(cm_norm, annot=True, fmt=".2%", cmap="Blues", cbar=True,
                xticklabels=["Benign (0)", "Malignant (1)"],
                yticklabels=["Benign (0)", "Malignant (1)"],
                annot_kws={"size": 13, "weight": "bold"}, ax=axes[0, 0])
    axes[0, 0].set_title(f"Normalized Confusion Matrix (Acc: {img_acc*100:.2f}%)", fontsize=13, fontweight='bold')
    axes[0, 0].set_xlabel("Predicted Diagnosis", fontsize=11, fontweight='bold')
    axes[0, 0].set_ylabel("True Pathological Diagnosis", fontsize=11, fontweight='bold')

    # Panel B: Raw Counts Confusion Matrix
    annot_matrix = np.array([[f"TN\n{tn}", f"FP\n{fp}"], [f"FN\n{fn}", f"TP\n{tp}"]])
    sns.heatmap(cm, annot=annot_matrix, fmt="", cmap="Purples", cbar=True,
                xticklabels=["Benign (0)", "Malignant (1)"],
                yticklabels=["Benign (0)", "Malignant (1)"],
                annot_kws={"size": 13, "weight": "bold"}, ax=axes[0, 1])
    axes[0, 1].set_title("Raw Counts Breakdown (TP / TN / FP / FN)", fontsize=13, fontweight='bold')
    axes[0, 1].set_xlabel("Predicted Diagnosis", fontsize=11, fontweight='bold')
    axes[0, 1].set_ylabel("True Pathological Diagnosis", fontsize=11, fontweight='bold')

    # Panel C: ROC Curve
    fpr, tpr, _ = roc_curve(test_targets, test_probs)
    axes[1, 0].plot(fpr, tpr, color="#1f77b4", lw=3, label=f"EffNetV2-ViT (AUC = {img_auc:.4f})")
    axes[1, 0].plot([0, 1], [0, 1], color="gray", lw=1.5, linestyle="--", label="Chance (AUC = 0.5000)")
    axes[1, 0].set_title("Receiver Operating Characteristic (ROC)", fontsize=13, fontweight='bold')
    axes[1, 0].set_xlabel("False Positive Rate (1 - Specificity)", fontsize=11, fontweight='bold')
    axes[1, 0].set_ylabel("True Positive Rate (Sensitivity)", fontsize=11, fontweight='bold')
    axes[1, 0].legend(loc="lower right", frameon=True, fontsize=11)

    # Panel D: Precision-Recall Curve
    precs, recs, _ = precision_recall_curve(test_targets, test_probs)
    baseline = sum(test_targets) / len(test_targets)
    axes[1, 1].plot(recs, precs, color="#2ca02c", lw=3, label=f"EffNetV2-ViT (PR-AUC = {img_pr_auc:.4f})")
    axes[1, 1].axhline(y=baseline, color="gray", linestyle="--", label=f"Baseline Prevalence ({baseline:.2f})")
    axes[1, 1].set_title("Precision-Recall Curve", fontsize=13, fontweight='bold')
    axes[1, 1].set_xlabel("Recall", fontsize=11, fontweight='bold')
    axes[1, 1].set_ylabel("Precision", fontsize=11, fontweight='bold')
    axes[1, 1].legend(loc="lower left", frameon=True, fontsize=11)

    plt.tight_layout()
    dashboard_path = os.path.join(args.output_dir, "clinical_evaluation_dashboard.png")
    plt.savefig(dashboard_path, dpi=300)
    plt.close()
    print(f"📊 Clinical evaluation dashboard saved to: {dashboard_path}")

    # 6. Grad-CAM Saliency Maps Generation (Paper Figure 6)
    print("🔬 Generating Grad-CAM interpretability visualizations...")
    grad_cam = EffNetV2_GradCAM(classifier)
    test_dataset = test_loader.dataset
    sample_indices = np.random.choice(len(test_dataset), min(4, len(test_dataset)), replace=False)

    fig, axes = plt.subplots(len(sample_indices), 3, figsize=(12, 3.5 * len(sample_indices)))
    fig.suptitle("EffNetV2-ViT Grad-CAM Interpretability (Matching Paper Figure 6)", fontsize=15, fontweight='bold')

    for row_idx, data_idx in enumerate(sample_indices):
        img_tensor, label, _ = test_dataset[data_idx]
        input_batch = img_tensor.unsqueeze(0).to(device)
        cam = grad_cam.generate(input_batch, target_class=label.item())

        img_np = img_tensor.permute(1, 2, 0).numpy()
        img_np = (img_np * np.array(norm_std)) + np.array(norm_mean)
        img_np = np.clip(img_np, 0, 1)

        cam_resized = cv2.resize(cam, (img_np.shape[1], img_np.shape[0]))
        heatmap = cv2.applyColorMap(np.uint8(255 * cam_resized), cv2.COLORMAP_JET)
        heatmap = np.float32(heatmap) / 255
        heatmap = heatmap[..., ::-1]

        overlay = np.clip(0.55 * img_np + 0.45 * heatmap, 0, 1)
        tag = "Benign" if label.item() == 0 else "Malignant"

        axes[row_idx, 0].imshow(img_np)
        axes[row_idx, 0].set_ylabel(f"Sample #{data_idx}\n({tag})", fontsize=10, fontweight='bold')
        axes[row_idx, 0].axis('off')

        axes[row_idx, 1].imshow(cam_resized, cmap='jet')
        axes[row_idx, 1].axis('off')

        axes[row_idx, 2].imshow(overlay)
        axes[row_idx, 2].axis('off')

    axes[0, 0].set_title("Biopsy Patch", fontsize=11, fontweight='bold')
    axes[0, 1].set_title("Grad-CAM Heatmap", fontsize=11, fontweight='bold')
    axes[0, 2].set_title("Overlay", fontsize=11, fontweight='bold')

    plt.tight_layout()
    gradcam_path = os.path.join(args.output_dir, "gradcam_interpretability.png")
    plt.savefig(gradcam_path, dpi=300)
    plt.close()
    print(f"🔬 Grad-CAM visualizations saved to: {gradcam_path}")

    print("\n🎉 Entire pipeline completed successfully!")

if __name__ == "__main__":
    main()
