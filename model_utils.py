"""
model_utils.py — Logique métier de l'outil de segmentation d'occupation des sols.

Contient : l'architecture du modèle (identique à celle entraînée dans le notebook
04_version_finale_fusionnee.ipynb), le chargement du checkpoint, l'inférence,
la colorisation des masques, les statistiques de surface et la détection de changement
entre deux dates.
"""

import io
import base64

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from PIL import Image


# --- Palette officielle DeepGlobe (7 classes) ---------------------------------------------
CLASS_NAMES = ["urban_land", "agriculture_land", "rangeland", "forest_land",
               "water", "barren_land", "unknown"]

CLASS_LABELS_FR = {
    "urban_land": "Zone urbaine",
    "agriculture_land": "Agriculture",
    "rangeland": "Prairie",
    "forest_land": "Forêt",
    "water": "Eau",
    "barren_land": "Terre nue",
    "unknown": "Inconnu",
}

CLASS_COLORS = {
    "urban_land": (0, 255, 255),
    "agriculture_land": (255, 255, 0),
    "rangeland": (255, 0, 255),
    "forest_land": (0, 255, 0),
    "water": (0, 0, 255),
    "barren_land": (255, 255, 255),
    "unknown": (30, 34, 42),
}

N_CLASSES = len(CLASS_NAMES)
TARGET_SIZE = (256, 256)


# --- Architecture (identique au notebook d'entraînement, V2) ------------------------------
class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1), nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1), nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class ResNetUNet(nn.Module):
    """U-Net avec encodeur ResNet34. Doit rester identique à la version utilisée pour
    l'entraînement (04_version_finale_fusionnee.ipynb), sinon le state_dict ne se charge pas."""

    def __init__(self, n_classes, pretrained=False):
        super().__init__()
        weights = torchvision.models.ResNet34_Weights.IMAGENET1K_V1 if pretrained else None
        resnet = torchvision.models.resnet34(weights=weights)

        self.stem = nn.Sequential(resnet.conv1, resnet.bn1, resnet.relu)
        self.pool = resnet.maxpool
        self.layer1 = resnet.layer1
        self.layer2 = resnet.layer2
        self.layer3 = resnet.layer3
        self.layer4 = resnet.layer4

        def up_block(in_ch, skip_ch, out_ch):
            return nn.ModuleDict({
                "up": nn.ConvTranspose2d(in_ch, out_ch, kernel_size=2, stride=2),
                "conv": ConvBlock(out_ch + skip_ch, out_ch),
            })

        self.dec4 = up_block(512, 256, 256)
        self.dec3 = up_block(256, 128, 128)
        self.dec2 = up_block(128, 64, 64)
        self.dec1 = up_block(64, 64, 64)
        self.dec0 = up_block(64, 0, 32)

        self.out_conv = nn.Conv2d(32, n_classes, kernel_size=1)

    def _decode(self, block, x, skip):
        x = block["up"](x)
        if skip is not None:
            x = torch.cat([x, skip], dim=1)
        return block["conv"](x)

    def forward(self, x):
        s0 = self.stem(x)
        p0 = self.pool(s0)
        e1 = self.layer1(p0)
        e2 = self.layer2(e1)
        e3 = self.layer3(e2)
        e4 = self.layer4(e3)

        d4 = self._decode(self.dec4, e4, e3)
        d3 = self._decode(self.dec3, d4, e2)
        d2 = self._decode(self.dec2, d3, e1)
        d1 = self._decode(self.dec1, d2, s0)
        d0 = self._decode(self.dec0, d1, None)
        return self.out_conv(d0)


# --- Chargement du modèle ------------------------------------------------------------------
# Mis en cache par app.py (st.cache_resource) : sans ça, Streamlit relance le script entier
# à chaque interaction (upload, clic bouton...), ce qui rechargerait le fichier .pt à chaque
# fois — coûteux pour un fichier de ~90 MB. Le cache garde le modèle en mémoire entre les runs.
def load_model(checkpoint_path, device="cpu"):
    """Charge un checkpoint entraîné (.pt). Retourne (model, meta_dict).
    meta_dict contient channel_mean/std, ignore_index, test_mean_iou si disponibles."""
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)

    n_classes = checkpoint.get("n_classes", N_CLASSES)
    model = ResNetUNet(n_classes=n_classes, pretrained=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    meta = {
        "channel_mean": checkpoint.get("channel_mean", [0.485, 0.456, 0.406]),
        "channel_std": checkpoint.get("channel_std", [0.229, 0.224, 0.225]),
        "ignore_index": checkpoint.get("ignore_index", CLASS_NAMES.index("unknown")),
        "test_mean_iou": checkpoint.get("test_mean_iou", None),
    }
    return model, meta


def build_demo_model(device="cpu"):
    """Modèle à poids aléatoires (non entraîné), pour tester l'application sans checkpoint.
    Les prédictions n'ont aucun sens, mais tout le pipeline (inférence, affichage, stats,
    détection de changement) est exercé de bout en bout."""
    model = ResNetUNet(n_classes=N_CLASSES, pretrained=False)
    model.to(device)
    model.eval()
    meta = {
        "channel_mean": [0.485, 0.456, 0.406],
        "channel_std": [0.229, 0.224, 0.225],
        "ignore_index": CLASS_NAMES.index("unknown"),
        "test_mean_iou": None,
    }
    return model, meta


# --- Inférence -------------------------------------------------------------------------------
def predict_mask(model, image: Image.Image, mean, std, device="cpu"):
    """Prend une image PIL RGB quelconque, retourne (image_redimensionnée, class_mask (H,W))."""
    image_resized = image.convert("RGB").resize(TARGET_SIZE, Image.BILINEAR)

    arr = np.array(image_resized).astype(np.float32) / 255.0
    tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)

    mean_t = torch.tensor(mean).view(1, 3, 1, 1)
    std_t = torch.tensor(std).view(1, 3, 1, 1)
    tensor = (tensor - mean_t) / std_t
    tensor = tensor.to(device)

    with torch.no_grad():
        logits = model(tensor)
        class_mask = logits.argmax(dim=1).squeeze(0).cpu().numpy()

    return image_resized, class_mask


# --- Colorisation & stats -------------------------------------------------------------------
def colorize_mask(class_mask):
    """class_mask (H, W) d'indices -> image RGB coloriée selon la palette DeepGlobe."""
    h, w = class_mask.shape
    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    for idx, name in enumerate(CLASS_NAMES):
        rgb[class_mask == idx] = CLASS_COLORS[name]
    return Image.fromarray(rgb)


def overlay_mask(image: Image.Image, mask_rgb: Image.Image, alpha=0.5):
    return Image.blend(image.convert("RGB"), mask_rgb.convert("RGB"), alpha)


def compute_surface_stats(class_mask, ignore_index=None):
    """Retourne une liste [(class_name, pct), ...] triée par % décroissant.
    La classe ignore_index (si fournie) est exclue du calcul du pourcentage."""
    total = class_mask.size
    stats = []
    excluded = 0
    for idx, name in enumerate(CLASS_NAMES):
        count = int((class_mask == idx).sum())
        if ignore_index is not None and idx == ignore_index:
            excluded += count
            continue
        stats.append((name, count))

    denom = total - excluded
    stats = [(name, (count / denom * 100) if denom > 0 else 0.0) for name, count in stats]
    stats.sort(key=lambda x: -x[1])
    return stats


# --- Détection de changement entre deux dates ------------------------------------------------
def compute_change_map(mask_a, mask_b, ignore_index=None):
    """Compare deux masques de classes (même taille). Retourne :
    - change_mask (H, W) bool : True là où la classe prédite a changé
    - pct_changed : % de la surface (hors ignore_index) qui a changé
    - top_transitions : liste des transitions de classe les plus fréquentes
    """
    valid = np.ones_like(mask_a, dtype=bool)
    if ignore_index is not None:
        valid &= (mask_a != ignore_index) & (mask_b != ignore_index)

    change_mask = (mask_a != mask_b) & valid
    pct_changed = float(change_mask.sum()) / max(1, valid.sum()) * 100

    transitions = {}
    changed_a = mask_a[change_mask]
    changed_b = mask_b[change_mask]
    for a, b in zip(changed_a.tolist(), changed_b.tolist()):
        key = (CLASS_NAMES[a], CLASS_NAMES[b])
        transitions[key] = transitions.get(key, 0) + 1

    top_transitions = sorted(transitions.items(), key=lambda x: -x[1])[:5]
    total_changed_px = max(1, change_mask.sum())
    top_transitions = [(frm, to, cnt / total_changed_px * 100) for (frm, to), cnt in top_transitions]

    return change_mask, pct_changed, top_transitions


def change_overlay_image(image: Image.Image, change_mask, highlight_color=(255, 60, 60), alpha=0.65):
    """Superpose une teinte rouge sur les pixels où le changement a été détecté."""
    base = np.array(image.convert("RGB")).astype(np.float32)
    overlay = base.copy()
    overlay[change_mask] = (
        (1 - alpha) * base[change_mask] + alpha * np.array(highlight_color, dtype=np.float32)
    )
    return Image.fromarray(overlay.astype(np.uint8))


# --- Helpers d'affichage ----------------------------------------------------------------------
def pil_to_base64(image: Image.Image) -> str:
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")
