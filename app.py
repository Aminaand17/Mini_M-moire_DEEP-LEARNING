"""
app.py — Outil de visualisation : occupation des sols à partir d'images satellite.

Lancement :  streamlit run app.py
"""

import time
import os
import tempfile

import streamlit as st
from PIL import Image

from model_utils import (
    load_model, build_demo_model, predict_mask, colorize_mask, overlay_mask,
    compute_surface_stats, compute_change_map, change_overlay_image, pil_to_base64,
    CLASS_NAMES, CLASS_LABELS_FR, CLASS_COLORS,
)

# Emplacement du modèle "embarqué" avec l'app : place ton fichier .pt entraîné ici avant de
# déployer (ex. checkpoints/deepglobe_unet_resnet34.pt) pour qu'il se charge automatiquement,
# sans que chaque visiteur ait à l'uploader lui-même.
DEFAULT_CHECKPOINT_PATH = os.path.join(os.path.dirname(__file__), "checkpoints", "deepglobe_unet_resnet34.pt")

# Mise en cache : le modèle n'est chargé/décodé qu'une fois par fichier (identifié par son
# contenu), pas à chaque interaction avec l'app (upload d'une image, clic sur un bouton, etc.).
# Streamlit ré-exécute le script entier à chaque interaction ; sans ce cache, un fichier .pt
# de ~90 MB serait rechargé depuis le disque à chaque clic, pour chaque visiteur.
@st.cache_resource(show_spinner=False)
def load_model_from_path_cached(path: str):
    return load_model(path)


@st.cache_resource(show_spinner=False)
def load_model_from_bytes_cached(checkpoint_bytes: bytes):
    with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as tmp:
        tmp.write(checkpoint_bytes)
        tmp_path = tmp.name
    return load_model(tmp_path)


@st.cache_resource(show_spinner=False)
def build_demo_model_cached():
    return build_demo_model()

st.set_page_config(
    page_title="Occupation des sols — Segmentation satellite",
    page_icon="🗺️",
    layout="wide",
)

# ============================================================================================
# STYLE — identité visuelle "carnet de terrain / carte topographique"
# Fond papier chaud, vert forêt, encre argile — plutôt qu'un thème sombre tech générique.
# IMPORTANT : le <style> reste isolé dans son propre st.markdown, sans rien d'autre autour,
# sans lignes vides ni commentaires à l'intérieur (évite un bug de rendu déjà rencontré).
# ============================================================================================
st.markdown(
    '<link href="https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,500;'
    '9..144,600&family=Inter:wght@400;500;600&family=IBM+Plex+Mono:wght@400;500;600&'
    'display=swap" rel="stylesheet">',
    unsafe_allow_html=True,
)

st.markdown("""<style>
:root {
    --paper: #F3EEE2;
    --card: #FBF8F1;
    --line: #D9CFB6;
    --ink: #23281F;
    --muted: #7A7161;
    --forest: #2F5233;
    --forest-soft: rgba(47, 82, 51, 0.10);
    --clay: #B5502E;
    --clay-soft: rgba(181, 80, 46, 0.12);
}
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
.stApp { background: var(--paper); color: var(--ink); }
section[data-testid="stSidebar"] { background: var(--card); border-right: 1px solid var(--line); }
section[data-testid="stSidebar"] * { color: var(--ink) !important; }
h1, h2, h3, .display-font { font-family: 'Fraunces', serif !important; font-weight: 600; letter-spacing: -0.01em; }
.mast { border-bottom: 2px solid var(--ink); padding-bottom: 16px; margin-bottom: 4px; }
.mast-eyebrow { font-family: 'IBM Plex Mono', monospace; font-size: 12px; letter-spacing: 0.14em; color: var(--forest); text-transform: uppercase; }
.mast-title { font-family: 'Fraunces', serif; font-size: 32px; font-weight: 600; color: var(--ink); margin: 4px 0 0 0; }
.mast-sub { font-family: 'IBM Plex Mono', monospace; font-size: 13px; color: var(--muted); margin-top: 6px; }
.legend-title { font-family: 'IBM Plex Mono', monospace; font-size: 11px; letter-spacing: 0.12em; color: var(--muted); text-transform: uppercase; margin: 18px 0 8px 0; }
.legend-row { display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 20px; }
.legend-chip { display: flex; align-items: center; gap: 7px; font-family: 'IBM Plex Mono', monospace; font-size: 12px; color: var(--ink); background: var(--card); border: 1px solid var(--line); padding: 5px 11px 5px 8px; border-radius: 2px; }
.legend-swatch { width: 10px; height: 10px; border-radius: 1px; border: 1px solid rgba(0,0,0,0.15); flex-shrink: 0; }
.plate { position: relative; background: var(--card); border: 1px solid var(--line); border-radius: 3px; padding: 16px; }
.plate::before { content: ''; position: absolute; inset: 5px; border: 1px solid var(--line); border-radius: 2px; pointer-events: none; }
.plate-label { font-family: 'IBM Plex Mono', monospace; font-size: 11px; letter-spacing: 0.1em; color: var(--forest); text-transform: uppercase; margin-bottom: 10px; }
.plate img { width: 100%; display: block; border-radius: 1px; }
.stat-row { margin-bottom: 11px; }
.stat-label-row { display: flex; justify-content: space-between; font-family: 'IBM Plex Mono', monospace; font-size: 12.5px; color: var(--ink); margin-bottom: 4px; }
.stat-track { height: 8px; background: var(--paper); border: 1px solid var(--line); border-radius: 2px; overflow: hidden; }
.stat-fill { height: 100%; }
.metric-box { background: var(--card); border: 1px solid var(--line); border-left: 3px solid var(--forest); border-radius: 2px; padding: 14px 18px; }
.metric-box.alert { border-left-color: var(--clay); }
.metric-value { font-family: 'Fraunces', serif; font-size: 26px; font-weight: 600; color: var(--forest); }
.metric-value.alert { color: var(--clay); }
.metric-label { font-family: 'IBM Plex Mono', monospace; font-size: 11px; color: var(--muted); letter-spacing: 0.08em; text-transform: uppercase; }
.transition-row { font-family: 'IBM Plex Mono', monospace; font-size: 12.5px; color: var(--ink); display: flex; justify-content: space-between; padding: 7px 0; border-bottom: 1px solid var(--line); }
div[data-testid="stFileUploader"] section { background: var(--paper); border: 1px dashed var(--line); }
.stButton button { background: var(--forest); color: var(--card); font-weight: 600; border: none; font-family: 'Fraunces', serif; border-radius: 2px; }
.stButton button:hover { background: #244027; color: var(--card); }
hr { border-color: var(--line) !important; }
</style>""", unsafe_allow_html=True)


def plate(image: Image.Image, label: str):
    b64 = pil_to_base64(image)
    st.markdown(f"""
    <div class="plate">
        <div class="plate-label">{label}</div>
        <img src="data:image/png;base64,{b64}" />
    </div>
    """, unsafe_allow_html=True)


def legend():
    chips = ""
    for name in CLASS_NAMES:
        r, g, b = CLASS_COLORS[name]
        chips += (f'<div class="legend-chip">'
                  f'<span class="legend-swatch" style="background: rgb({r},{g},{b})"></span>'
                  f'{CLASS_LABELS_FR[name]}</div>')
    st.markdown('<div class="legend-title">Légende des classes</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="legend-row">{chips}</div>', unsafe_allow_html=True)


def stat_bars(stats):
    for name, pct in stats:
        r, g, b = CLASS_COLORS[name]
        color = f"rgb({r},{g},{b})"
        st.markdown(f"""
        <div class="stat-row">
            <div class="stat-label-row"><span>{CLASS_LABELS_FR[name]}</span><span>{pct:.1f}%</span></div>
            <div class="stat-track"><div class="stat-fill" style="width:{pct}%; background:{color};"></div></div>
        </div>
        """, unsafe_allow_html=True)


def metric(value, label, alert=False):
    cls = " alert" if alert else ""
    st.markdown(f'<div class="metric-box{cls}"><div class="metric-value{cls}">{value}</div>'
                f'<div class="metric-label">{label}</div></div>', unsafe_allow_html=True)


# ============================================================================================
# SIDEBAR — fiche de terrain
# ============================================================================================
with st.sidebar:
    st.markdown('<div class="mast-eyebrow">Sujet 15</div>', unsafe_allow_html=True)
    st.markdown('<div class="mast-title" style="font-size:21px;">Fiche de terrain</div>',
                unsafe_allow_html=True)
    st.write("")

    default_available = os.path.exists(DEFAULT_CHECKPOINT_PATH)

    st.markdown("**Modèle**")
    if default_available:
        st.caption("✓ Modèle entraîné détecté et prêt à l'emploi (chargement automatique).")
    checkpoint_file = st.file_uploader(
        "Remplacer par un autre checkpoint (.pt), optionnel" if default_available
        else "Checkpoint entraîné (.pt)",
        type=["pt"],
        help="Le fichier sauvegardé par le notebook, ex. deepglobe_unet_resnet34.pt"
    )
    use_demo = st.checkbox(
        "Mode démo (sans modèle réel)", value=(not default_available and checkpoint_file is None),
        help="Utilise un modèle non entraîné pour tester l'interface. Les prédictions n'ont "
             "pas de sens, mais tout le pipeline (affichage, statistiques, changement) fonctionne."
    )

    st.write("")
    st.markdown("**Image(s) satellite**")
    image_a_file = st.file_uploader("Image — Date A (obligatoire)", type=["jpg", "jpeg", "png"])
    image_b_file = st.file_uploader("Image — Date B (optionnel, détection de changement)",
                                     type=["jpg", "jpeg", "png"])

    st.write("")
    run = st.button("▶  Lancer l'analyse", use_container_width=True)


# ============================================================================================
# EN-TÊTE
# ============================================================================================
st.markdown("""
<div class="mast">
    <div class="mast-eyebrow">Suivi de l'occupation des sols</div>
    <p class="mast-title">Segmentation d'images satellite</p>
    <p class="mast-sub">Image en entrée → masque colorié pixel par pixel + statistiques de surface par classe</p>
</div>
""", unsafe_allow_html=True)
legend()

# ============================================================================================
# LOGIQUE PRINCIPALE
# ============================================================================================
if run:
    if image_a_file is None:
        st.warning("Charge au moins une image (Date A) dans la fiche de terrain à gauche.")
        st.stop()

    with st.spinner("Chargement du modèle…"):
        if checkpoint_file is not None:
            model, meta = load_model_from_bytes_cached(checkpoint_file.getvalue())
            st.success(f"Modèle uploadé chargé — mean IoU test : {meta['test_mean_iou']:.3f}"
                       if meta.get("test_mean_iou") is not None else "Modèle uploadé chargé.")
        elif default_available and not use_demo:
            model, meta = load_model_from_path_cached(DEFAULT_CHECKPOINT_PATH)
            st.success(f"Modèle par défaut chargé — mean IoU mesuré sur le jeu de test : "
                       f"{meta['test_mean_iou']:.3f}" if meta.get("test_mean_iou") is not None
                       else "Modèle par défaut chargé.")
        else:
            model, meta = build_demo_model_cached()
            st.info("Mode démo actif : modèle non entraîné, prédictions arbitraires — "
                     "utile pour vérifier que l'outil fonctionne, pas pour analyser une vraie zone.")

    t0 = time.time()
    image_a = Image.open(image_a_file)
    resized_a, mask_a = predict_mask(model, image_a, meta["channel_mean"], meta["channel_std"])
    colored_a = colorize_mask(mask_a)
    overlay_a = overlay_mask(resized_a, colored_a, alpha=0.55)
    inference_time = time.time() - t0

    st.write("")
    st.markdown("### Résultat — Date A")
    col1, col2, col3 = st.columns(3)
    with col1:
        plate(resized_a, "Image d'entrée")
    with col2:
        plate(colored_a, "Masque prédit")
    with col3:
        plate(overlay_a, "Superposition")

    st.write("")
    colA, colB = st.columns([1.3, 1])
    with colA:
        st.markdown("**Statistiques de surface par classe**")
        stats_a = compute_surface_stats(mask_a, ignore_index=meta.get("ignore_index"))
        stat_bars(stats_a)
    with colB:
        metric(f"{inference_time*1000:.0f} ms", "Temps d'inférence")
        st.write("")
        dominant = stats_a[0]
        metric(CLASS_LABELS_FR[dominant[0]], f"Classe dominante ({dominant[1]:.1f}%)")

    # --- Détection de changement, si une deuxième date est fournie ---
    if image_b_file is not None:
        image_b = Image.open(image_b_file)
        resized_b, mask_b = predict_mask(model, image_b, meta["channel_mean"], meta["channel_std"])
        colored_b = colorize_mask(mask_b)

        change_mask, pct_changed, transitions = compute_change_map(
            mask_a, mask_b, ignore_index=meta.get("ignore_index"))
        change_img = change_overlay_image(resized_a, change_mask)

        st.write("---")
        st.markdown("### Détection de changement — Date A → Date B")

        col1, col2, col3 = st.columns(3)
        with col1:
            plate(resized_b, "Image — Date B")
        with col2:
            plate(colored_b, "Masque — Date B")
        with col3:
            plate(change_img, "Zones changées")

        st.write("")
        colA, colB = st.columns([1, 1.3])
        with colA:
            metric(f"{pct_changed:.1f}%", "Surface changée entre A et B", alert=True)
        with colB:
            if transitions:
                st.markdown("**Principales transitions détectées**")
                for frm, to, pct in transitions:
                    st.markdown(f'<div class="transition-row">'
                                f'<span>{CLASS_LABELS_FR[frm]} → {CLASS_LABELS_FR[to]}</span>'
                                f'<span>{pct:.1f}%</span></div>', unsafe_allow_html=True)
            else:
                st.markdown("*Aucun changement détecté entre les deux images.*")

else:
    st.info("Charge une image satellite (et, en option, une deuxième image de la même zone à "
            "une autre date) dans la fiche de terrain à gauche, puis clique sur **Lancer l'analyse**.")
