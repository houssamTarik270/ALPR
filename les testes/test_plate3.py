"""
=============================================================================
  ALPR — Reconnaissance Automatique des Plaques Marocaines
  Projet : DPM_PROJECT | EST Beni Mellal
=============================================================================
  Structure réelle du projet :
    DPM_PROJECT/
    ├── images/                   ← images de test
    ├── dataset/                  ← data.yaml + splits
    ├── models/                   ← (vide)
    ├── runs/detect/runs/moroccan_plate_training/weights/best.pt  ✅
    ├── test_plate.py             ← CE FICHIER
    ├── train.py / resume_train.py / camera_live.py
    └── yolo11n.pt
=============================================================================
  Version PaddleOCR détectée : NOUVELLE API (predict au lieu de ocr)
  CORRECTIONS APPLIQUÉES :
    ✅ ocr.ocr(img, cls=False)  →  ocr.predict(img)
    ✅ show_log supprimé        →  évite ValueError
    ✅ use_angle_cls=False      →  désactivé proprement
=============================================================================
"""

import cv2
import numpy as np
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

import arabic_reshaper
from bidi.algorithm import get_display

from ultralytics import YOLO
from paddleocr import PaddleOCR

# ---------------------------------------------------------------------------
# CHEMINS
# ---------------------------------------------------------------------------

BASE_DIR   = Path(__file__).parent

# ✅ Modèle entraîné sur les plaques marocaines
MODEL_PATH = (BASE_DIR / "runs" / "detect" / "runs"
              / "moroccan_plate_training" / "weights" / "best.pt")

# Dossier images de test
IMAGES_DIR  = BASE_DIR / "images"

# Image à tester — options : 12k.jpg | 13k.jpg | 13kk.png | 14k.png | img.jpg | test.jpg
IMAGE_NAME  = "test.jpg"
IMAGE_PATH  = IMAGES_DIR / IMAGE_NAME
OUTPUT_PATH = IMAGES_DIR / f"result_{IMAGE_NAME}"

# Police arabe (Windows)
FONT_PATH  = "C:/Windows/Fonts/arial.ttf"
FONT_SIZE  = 30
CONF_THRESH = 0.25

# ---------------------------------------------------------------------------
# DÉTECTION DE LA VERSION PADDLEOCR
# ---------------------------------------------------------------------------

def get_ocr_version(ocr: PaddleOCR) -> str:
    """
    Détecte si on est sur l'ancienne API (ocr.ocr) ou la nouvelle (ocr.predict).
    Retourne 'new' ou 'old'.
    """
    if hasattr(ocr, "predict"):
        return "new"
    return "old"

# ---------------------------------------------------------------------------
# INITIALISATION
# ---------------------------------------------------------------------------

def init_ocr() -> PaddleOCR:
    """
    Initialise PaddleOCR compatible avec les nouvelles versions.

    CORRECTIONS :
      ✅ show_log supprimé         → ValueError: Unknown argument
      ✅ use_angle_cls=False       → désactivé (plaques horizontales)
      ✅ Pas de cls= dans predict  → TypeError sur nouvelle API
    """
    print("[INIT] Chargement PaddleOCR ...")
    ocr = PaddleOCR(
        use_angle_cls=False,
        lang="en",
    )
    version = get_ocr_version(ocr)
    print(f"[INIT] PaddleOCR ✓  (API détectée : {'nouvelle → predict()' if version == 'new' else 'ancienne → ocr()'})")
    return ocr


def load_model(model_path: Path) -> YOLO:
    if not model_path.exists():
        raise FileNotFoundError(
            f"\n❌ Modèle introuvable : {model_path}"
            f"\n   Chemin attendu : {model_path.relative_to(BASE_DIR)}"
        )
    print(f"[INIT] Modèle YOLO : ...{str(model_path)[-60:]}")
    model = YOLO(str(model_path))
    print("[INIT] Modèle YOLO ✓")
    return model

# ---------------------------------------------------------------------------
# DÉTECTION YOLO
# ---------------------------------------------------------------------------

def detect_best_plate(model: YOLO, image: np.ndarray, conf_thresh: float):
    """
    Retourne la boîte avec le score le plus élevé via np.argmax.
    Retourne : (x1, y1, x2, y2, conf)  ou  None.
    """
    results     = model(image, conf=conf_thresh, verbose=False)
    boxes       = results[0].boxes

    if boxes is None or len(boxes) == 0:
        print("[DÉTECTION] ⚠️  Aucune plaque détectée.")
        return None

    confidences = boxes.conf.cpu().numpy()
    best_idx    = int(np.argmax(confidences))
    best_box    = boxes.xyxy[best_idx].cpu().numpy().astype(int)
    best_conf   = float(confidences[best_idx])

    x1, y1, x2, y2 = best_box
    print(f"[DÉTECTION] ✅ conf={best_conf:.2f}  boîte=({x1},{y1})→({x2},{y2})")
    return x1, y1, x2, y2, best_conf

# ---------------------------------------------------------------------------
# PRÉ-TRAITEMENT
# ---------------------------------------------------------------------------

def preprocess_plate(plate_img: np.ndarray) -> np.ndarray:
    """Gris → CLAHE → Bilatéral → Seuillage adaptatif → BGR."""
    gray     = cv2.cvtColor(plate_img, cv2.COLOR_BGR2GRAY)
    clahe    = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)
    denoised = cv2.bilateralFilter(enhanced, d=9, sigmaColor=75, sigmaSpace=75)
    thresh   = cv2.adaptiveThreshold(
        denoised, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY, 15, 8
    )
    return cv2.cvtColor(thresh, cv2.COLOR_GRAY2BGR)

# ---------------------------------------------------------------------------
# OCR — COMPATIBLE ANCIENNE ET NOUVELLE API
# ---------------------------------------------------------------------------

def run_ocr(ocr: PaddleOCR, plate_img: np.ndarray) -> str:
    """
    Lit le texte de la plaque.

    ✅ CORRECTION PRINCIPALE :
       Ancienne API : ocr.ocr(img, cls=False)   → dépréciée, génère TypeError
       Nouvelle API : ocr.predict(img)           → syntaxe correcte

    La fonction détecte automatiquement la version et utilise la bonne méthode.
    """
    version = get_ocr_version(ocr)
    texts   = []

    try:
        if version == "new":
            # ─── NOUVELLE API (PaddleOCR récent) ──────────────────────────
            # predict() retourne une liste de résultats par image
            result = ocr.predict(plate_img)

            # result[0] peut être un dict ou une liste selon la version
            if result and isinstance(result[0], dict):
                # Format dict : {'rec_texts': [...], 'rec_scores': [...], ...}
                rec_texts  = result[0].get("rec_texts", [])
                rec_scores = result[0].get("rec_scores", [])
                for text, score in zip(rec_texts, rec_scores):
                    if text.strip():
                        print(f"[OCR]  fragment='{text}'  conf={score:.2f}")
                        texts.append(text.strip())

            elif result and isinstance(result[0], list):
                # Format liste : [[points, (texte, conf)], ...]
                for line in result[0]:
                    if line and len(line) >= 2:
                        text, confidence = line[1]
                        if text.strip():
                            print(f"[OCR]  fragment='{text}'  conf={confidence:.2f}")
                            texts.append(text.strip())
        else:
            # ─── ANCIENNE API ─────────────────────────────────────────────
            result = ocr.ocr(plate_img, cls=False)
            if result and result[0]:
                for line in result[0]:
                    text, confidence = line[1]
                    if text.strip():
                        print(f"[OCR]  fragment='{text}'  conf={confidence:.2f}")
                        texts.append(text.strip())

    except Exception as e:
        print(f"[OCR] ⚠️  Erreur OCR : {e}")
        # Tentative de fallback sur l'autre méthode
        try:
            print("[OCR] Tentative fallback ...")
            result = ocr.predict(plate_img) if version == "old" else ocr.ocr(plate_img, cls=False)
            if result and result[0]:
                for line in (result[0] if isinstance(result[0], list) else []):
                    if isinstance(line, list) and len(line) >= 2:
                        text, confidence = line[1]
                        if text.strip():
                            texts.append(text.strip())
        except Exception as e2:
            print(f"[OCR] ❌ Fallback échoué : {e2}")

    if not texts:
        print("[OCR] ⚠️  Aucun texte détecté.")
        return ""

    full_text = " ".join(texts).strip()
    print(f"[OCR] ✅ Texte : '{full_text}'")
    return full_text

# ---------------------------------------------------------------------------
# AFFICHAGE ARABE — Pillow
# ---------------------------------------------------------------------------

def reshape_arabic(text: str) -> str:
    return get_display(arabic_reshaper.reshape(text))


def draw_result(
    image_bgr:  np.ndarray,
    box:        tuple,
    plate_text: str,
    conf:       float,
) -> np.ndarray:
    x1, y1, x2, y2 = box
    pil_img = Image.fromarray(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB))
    draw    = ImageDraw.Draw(pil_img)

    try:
        font = ImageFont.truetype(FONT_PATH, FONT_SIZE)
    except (IOError, OSError):
        print(f"[WARN] Police '{FONT_PATH}' introuvable — police par défaut.")
        font = ImageFont.load_default()

    # Rectangle vert
    draw.rectangle([(x1, y1), (x2, y2)], outline=(0, 220, 0), width=3)

    # Texte arabe remis en forme
    display_text = reshape_arabic(plate_text) if plate_text else "Non détecté"
    label        = f"{display_text}  ({conf:.0%})"

    bb = draw.textbbox((0, 0), label, font=font)
    tw, th = bb[2] - bb[0], bb[3] - bb[1]

    text_y = y1 - th - 10 if y1 - th - 10 > 0 else y2 + 6
    draw.rectangle([(x1, text_y - 4), (x1 + tw + 10, text_y + th + 4)], fill=(0, 220, 0))
    draw.text((x1 + 5, text_y), label, font=font, fill=(0, 0, 0))

    return cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)

# ---------------------------------------------------------------------------
# PIPELINE PRINCIPAL
# ---------------------------------------------------------------------------

def process_image(image_path: Path, model: YOLO, ocr: PaddleOCR) -> str:
    if not image_path.exists():
        available = [f.name for f in IMAGES_DIR.glob("*") if f.is_file()]
        raise FileNotFoundError(
            f"\n❌ Image introuvable : {image_path}"
            f"\n   Disponibles dans images/ : {available}"
        )

    image = cv2.imread(str(image_path))
    if image is None:
        raise ValueError(f"OpenCV ne peut pas lire : {image_path}")

    print(f"\n[INFO] Image : {image_path.name}  ({image.shape[1]}×{image.shape[0]} px)")

    # Détection
    detection = detect_best_plate(model, image, CONF_THRESH)
    if detection is None:
        return ""
    x1, y1, x2, y2, conf = detection

    # Recadrage + prétraitement
    h, w       = image.shape[:2]
    margin     = 5
    plate_crop = image[max(0, y1-margin):min(h, y2+margin),
                       max(0, x1-margin):min(w, x2+margin)]
    processed  = preprocess_plate(plate_crop)

    # Debug
    cv2.imwrite(str(IMAGES_DIR / f"debug_crop_{image_path.name}"),      plate_crop)
    cv2.imwrite(str(IMAGES_DIR / f"debug_processed_{image_path.name}"), processed)

    # OCR
    plate_text = run_ocr(ocr, processed)

    # Annotation + sauvegarde
    annotated = draw_result(image, (x1, y1, x2, y2), plate_text, conf)
    cv2.imwrite(str(OUTPUT_PATH), annotated)
    print(f"[INFO] Résultat → images/result_{image_path.name}")

    cv2.imshow("ALPR — DPM_PROJECT", annotated)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

    return plate_text

# ---------------------------------------------------------------------------
# POINT D'ENTRÉE
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("=" * 58)
    print("  ALPR — Plaques Marocaines | DPM_PROJECT")
    print("  Modèle : moroccan_plate_training/weights/best.pt")
    print("=" * 58)

    model = load_model(MODEL_PATH)
    ocr   = init_ocr()

    # ── MODE 1 : une seule image ────────────────────────────────────────────
    print(f"\n[MODE] Image unique → images/{IMAGE_NAME}")
    plate = process_image(IMAGE_PATH, model, ocr)
    print(f"\n{'✅' if plate else '❌'}  Plaque : {plate if plate else 'Non reconnue'}")

    # ── MODE 2 : toutes les images (décommentez pour activer) ───────────────
    # from test_plate import process_all_images
    # process_all_images(model, ocr)
