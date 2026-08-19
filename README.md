# Outil — Suivi de l'occupation des sols par segmentation satellite

Application fonctionnelle : une image satellite en entrée → un masque de segmentation colorié,
des statistiques de surface par classe, et (si deux images de la même zone à des dates
différentes sont fournies) une carte des changements.

## Lancer l'application (n'importe quel ordinateur avec Python)

```bash
# 1. Installer les dépendances (une seule fois)
pip install -r requirements.txt

# 2. Lancer l'application
streamlit run app.py
```

Une page s'ouvre automatiquement dans le navigateur (sinon, ouvrir l'URL affichée dans le
terminal, en général `http://localhost:8501`).

## Avant de déployer : intégrer le modèle entraîné

Pour qu'un tiers (évaluateur, camarade) puisse utiliser l'outil **sans avoir à uploader le
fichier `.pt` lui-même**, place le modèle entraîné directement dans le projet :

```
outil_visualiseur/
├── app.py
├── model_utils.py
├── requirements.txt
├── README.md
└── checkpoints/
    └── deepglobe_unet_resnet34.pt   ← à créer, mets le fichier ici
```

L'app détecte automatiquement ce fichier au démarrage et le charge — plus besoin de l'uploader
à chaque visite. L'upload manuel reste possible en option (pour tester un autre modèle), mais
n'est plus obligatoire une fois le modèle intégré au dépôt.

**Attention à la taille** : ce fichier fait ~90-100 MB, proche de la limite de 100 MB de GitHub
pour un fichier normal. Si le commit échoue à cause de la taille, utilise Git LFS
(`git lfs track "*.pt"`) ou héberge le fichier ailleurs (Hugging Face, Google Drive) avec un
téléchargement automatique au démarrage — demande si tu veux ce second mode.

## Utilisation

1. **Panneau de gauche** : si le modèle a été intégré au dépôt (voir section précédente), il se
   charge automatiquement — rien à faire. Sinon, uploader le fichier `.pt` du modèle entraîné
   (ex. `deepglobe_unet_resnet34.pt`). Sans aucun des deux, l'app se met en **mode démo** (modèle
   non entraîné) — utile pour vérifier que l'outil fonctionne.
2. Uploader une image satellite (**Date A**, obligatoire).
3. En option, uploader une deuxième image de la **même zone à une autre date** (Date B) pour
   activer la détection de changement.
4. Cliquer sur **Lancer l'analyse**.

## Ce que montre l'outil

- L'image d'entrée, le masque prédit (colorié selon la légende des 7 classes DeepGlobe), et une
  superposition des deux
- Les statistiques de surface (% de chaque classe dans l'image)
- Le temps d'inférence et la classe dominante
- Si Date B est fournie : le masque de la deuxième date, une carte mettant en évidence les zones
  qui ont changé de classe entre les deux dates, le % de surface changée, et les transitions de
  classe les plus fréquentes (ex. "Forêt → Agriculture")

## Fichiers

| Fichier | Rôle |
|---|---|
| `app.py` | Interface (Streamlit) |
| `model_utils.py` | Logique métier : architecture du modèle, inférence, colorisation, statistiques, détection de changement — testée indépendamment de l'interface |
| `requirements.txt` | Dépendances Python |

## Note technique

L'architecture du modèle dans `model_utils.py` (`ResNetUNet`) doit rester identique à celle
utilisée pour l'entraînement dans le notebook, sinon le chargement du `.pt` échoue. Si tu
modifies l'architecture dans le notebook, reporte le même changement ici.
