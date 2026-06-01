"""
=============================================================================
  ALPR — Reconnaissance Automatique des Plaques Marocaines
  Projet : DPM_PROJECT | EST Beni Mellal
=============================================================================
  CORRECTIONS v4 — Diagnostic confirmé :
    ✅ PaddleOCR 3.5.0 + PaddlePaddle 3.3.1
    ✅ Bug oneDNN corrigé → os.environ["FLAGS_use_mkldnn"] = "0"
    ✅ use_angle_cls remplacé par use_textline_orientation (API v3)
    ✅ Modèle mobile utilisé (évite le crash ConvertPirAttribute)
    ✅ predict() retourne un itérateur → list() nécessaire
    ✅ Parsing du format PaddleOCR 3.x (objet avec attributs)
=============================================================================
"""

import os

# ─── DÉSACTIVER oneDNN AVANT tout import paddle ────────────────────────────
# Corrige : ConvertPirAttribute2RuntimeAttribute not support
os.environ["FLAGS_use_mkldnn"]      = "0"
os.environ["FLAGS_call_stack_level"] = "0"   # réduit le bruit dans les logs
# ──────────────────────────────────────────────────────────────────────────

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

BASE_DIR    = Path(__file__).parent
MODEL_PATH  = (BASE_DIR / "runs" / "detect" / "runs"
               / "moroccan_plate_training" / "weights" / "best.pt")
IMAGES_DIR  = BASE_DIR / "images"

IMAGE_NAME  = "test.jpg"   # ← changez ici : 12k.jpg | 13k.jpg | 13kk.png …
IMAGE_PATH  = IMAGES_DIR / IMAGE_NAME
OUTPUT_PATH = IMAGES_DIR / f"result_{IMAGE_NAME}"

FONT_PATH   = "C:/Windows/Fonts/arial.ttf"
FONT_SIZE   = 30
CONF_THRESH = 0.25

# ---------------------------------------------------------------------------
# INITIALISATION
# ---------------------------------------------------------------------------

def init_ocr() -> PaddleOCR:
    """
    PaddleOCR 3.5.0 — API v3.
    Corrections :
      ✅ use_textline_orientation=False  (remplace use_angle_cls déprécié)
      ✅ ocr_version='PP-OCRv4'          (stable, évite le crash oneDNN v5)
      ✅ det_model_name + rec_model_name en mobile (léger, compatible)
    """
    print("[INIT] Chargement PaddleOCR 3.x ...")
    ocr = PaddleOCR(
        use_textline_orientation=False,   # remplace use_angle_cls
        lang="en",
        # Forcer les modèles mobiles — stables sur Windows + oneDNN désactivé
        det_model_name="PP-OCRv4_mobile_det",
        rec_model_name="en_PP-OCRv4_mobile_rec",
    )
    print("[INIT] PaddleOCR ✓")
    return ocr


def load_model(model_path: Path) -> YOLO:
    if not model_path.exists():
        raise FileNotFoundError(f"❌ Modèle introuvable : {model_path}")
    print(f"[INIT] Modèle YOLO chargé ✓")
    return YOLO(str(model_path))

# ---------------------------------------------------------------------------
# DÉTECTION YOLO
# ---------------------------------------------------------------------------

def detect_best_plate(model: YOLO, image: np.ndarray, conf_thresh: float):
    """Retourne la boîte avec le meilleur score via np.argmax."""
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
# PRÉ-TRAITEMENTS
# ---------------------------------------------------------------------------

def preprocess_otsu(img: np.ndarray) -> np.ndarray:
    """Seuillage Otsu — optimal pour plaque blanche / chiffres noirs."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    _, thresh = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return cv2.cvtColor(thresh, cv2.COLOR_GRAY2BGR)


def preprocess_adaptive(img: np.ndarray) -> np.ndarray:
    """Seuillage adaptatif — bon pour éclairage variable."""
    gray     = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    clahe    = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)
    thresh   = cv2.adaptiveThreshold(
        enhanced, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY, 15, 8)
    return cv2.cvtColor(thresh, cv2.COLOR_GRAY2BGR)


def resize_plate(img: np.ndarray, target_h: int = 80) -> np.ndarray:
    """Agrandit la plaque si trop petite pour l'OCR."""
    h, w = img.shape[:2]
    if h < target_h:
        scale = target_h / h
        img   = cv2.resize(img, (int(w * scale), target_h), interpolation=cv2.INTER_CUBIC)
    return img

# ---------------------------------------------------------------------------
# PARSING DU RÉSULTAT PaddleOCR 3.x
# ---------------------------------------------------------------------------

def parse_ocr_result(result) -> list[str]:
    """
    PaddleOCR 3.x retourne un générateur / liste d'objets custom.
    Cette fonction extrait les textes quel que soit le format exact.

    Formats gérés :
      - dict avec clé 'rec_texts'
      - objet avec attribut rec_texts
      - liste de [box, (texte, score)]
      - liste de strings
    """
    texts = []

    if result is None:
        return texts

    # predict() peut retourner un générateur → forcer l'évaluation
    if hasattr(result, "__iter__") and not isinstance(result, (list, dict)):
        result = list(result)

    items = result if isinstance(result, list) else [result]

    for item in items:
        # ── Format dict ──────────────────────────────────────────────────
        if isinstance(item, dict):
            recs    = item.get("rec_texts",  item.get("text", []))
            scores  = item.get("rec_scores", item.get("score", []))
            if isinstance(recs, (list, tuple)):
                for t, s in zip(recs, scores if scores else [1.0]*len(recs)):
                    t = str(t).strip()
                    if t:
                        print(f"   fragment='{t}'  score={float(s):.2f}")
                        texts.append(t)
            continue

        # ── Format objet custom (PaddleOCR 3.x PredictResult) ───────────
        if hasattr(item, "rec_texts"):
            recs   = item.rec_texts  if hasattr(item, "rec_texts")  else []
            scores = item.rec_scores if hasattr(item, "rec_scores") else [1.0]*len(recs)
            for t, s in zip(recs, scores):
                t = str(t).strip()
                if t:
                    print(f"   fragment='{t}'  score={float(s):.2f}")
                    texts.append(t)
            continue

        # ── Format liste imbriquée ancienne API ──────────────────────────
        if isinstance(item, list):
            for line in item:
                if line is None:
                    continue
                # ligne = [points, (texte, conf)]
                if isinstance(line, (list, tuple)) and len(line) >= 2:
                    content = line[1]
                    if isinstance(content, (list, tuple)) and len(content) >= 1:
                        t = str(content[0]).strip()
                        s = float(content[1]) if len(content) >= 2 else 1.0
                        if t:
                            print(f"   fragment='{t}'  score={s:.2f}")
                            texts.append(t)
            continue

        # ── Format string brut ───────────────────────────────────────────
        if isinstance(item, str) and item.strip():
            texts.append(item.strip())

    return texts

# ---------------------------------------------------------------------------
# OCR — MULTI-VARIANTES
# ---------------------------------------------------------------------------

def run_ocr(ocr: PaddleOCR, plate_crop: np.ndarray) -> str:
    """
    Essaie plusieurs pré-traitements jusqu'à obtenir un résultat.
    PaddleOCR 3.x → ocr.predict() sans argument supplémentaire.
    """
    plate_resized = resize_plate(plate_crop, target_h=80)

    variants = [
        ("couleur originale",  plate_resized),
        ("Otsu",               preprocess_otsu(plate_resized)),
        ("adaptatif",          preprocess_adaptive(plate_resized)),
    ]

    for name, img in variants:
        print(f"[OCR] Variante : {name} ...")
        try:
            # ── PaddleOCR 3.x : predict() sans cls= ──────────────────────
            result = ocr.predict(img)

            texts = parse_ocr_result(result)
            if texts:
                full = " ".join(texts).strip()
                print(f"[OCR] ✅ '{full}'  (variante: {name})")
                return full
            else:
                print(f"[OCR]    Aucun texte sur cette variante.")

        except Exception as e:
            print(f"[OCR] ⚠️  Erreur ({name}) : {e}")

    print("[OCR] ❌ Toutes les variantes ont échoué.")
    return ""

# ---------------------------------------------------------------------------
# AFFICHAGE ARABE — Pillow
# ---------------------------------------------------------------------------

def reshape_arabic(text: str) -> str:
    return get_display(arabic_reshaper.reshape(text))


def draw_result(image_bgr, box, plate_text, conf) -> np.ndarray:
    x1, y1, x2, y2 = box
    pil_img = Image.fromarray(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB))
    draw    = ImageDraw.Draw(pil_img)

    try:
        font = ImageFont.truetype(FONT_PATH, FONT_SIZE)
    except (IOError, OSError):
        font = ImageFont.load_default()

    # Rectangle détection
    draw.rectangle([(x1, y1), (x2, y2)], outline=(0, 220, 0), width=3)

    display_text = reshape_arabic(plate_text) if plate_text else "Non detecte"
    label        = f"{display_text}  ({conf:.0%})"

    bb = draw.textbbox((0, 0), label, font=font)
    tw, th = bb[2] - bb[0], bb[3] - bb[1]
    text_y = y1 - th - 10 if y1 - th - 10 > 0 else y2 + 6

    bg = (0, 200, 0) if plate_text else (200, 50, 50)
    fg = (0, 0, 0)   if plate_text else (255, 255, 255)
    draw.rectangle([(x1, text_y - 4), (x1 + tw + 10, text_y + th + 4)], fill=bg)
    draw.text((x1 + 5, text_y), label, font=font, fill=fg)

    return cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)

# ---------------------------------------------------------------------------
# PIPELINE
# ---------------------------------------------------------------------------

def process_image(image_path: Path, model: YOLO, ocr: PaddleOCR) -> str:
    if not image_path.exists():
        available = [f.name for f in IMAGES_DIR.glob("*") if f.is_file()]
        raise FileNotFoundError(f"❌ {image_path.name} introuvable.\n  Disponibles : {available}")

    image = cv2.imread(str(image_path))
    if image is None:
        raise ValueError(f"OpenCV ne peut pas lire : {image_path}")
    print(f"\n[INFO] {image_path.name}  {image.shape[1]}×{image.shape[0]} px")

    detection = detect_best_plate(model, image, CONF_THRESH)
    if detection is None:
        return ""
    x1, y1, x2, y2, conf = detection

    h, w   = image.shape[:2]
    margin = 5
    plate_crop = image[max(0,y1-margin):min(h,y2+margin),
                       max(0,x1-margin):min(w,x2+margin)]

    # Sauvegarde debug
    cv2.imwrite(str(IMAGES_DIR / f"debug_crop_{image_path.name}"), plate_crop)
    print(f"[DEBUG] Plaque : {plate_crop.shape[1]}×{plate_crop.shape[0]} px")

    plate_text = run_ocr(ocr, plate_crop)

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
    print("  ALPR — Plaques Marocaines | DPM_PROJECT  v4")
    print(f"  Image : images/{IMAGE_NAME}")
    print("=" * 58)

    model = load_model(MODEL_PATH)
    ocr   = init_ocr()

    plate = process_image(IMAGE_PATH, model, ocr)
    print(f"\n{'✅' if plate else '❌'}  Plaque lue : {plate if plate else 'Non reconnue'}")
