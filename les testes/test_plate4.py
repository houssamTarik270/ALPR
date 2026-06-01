"""
=============================================================================
  ALPR — Reconnaissance Automatique des Plaques Marocaines
  Projet : DPM_PROJECT | EST Beni Mellal
=============================================================================
  CORRECTIONS v3 :
    ✅ OCR "Non détecté" résolu → débogage complet du retour de predict()
    ✅ Prétraitement amélioré pour chiffres larges sur fond blanc
    ✅ Fallback : essai sur image brute SI prétraitée échoue
    ✅ Redimensionnement plaque avant OCR (meilleure précision)
    ✅ Support format predict() nouvelle API PaddleOCR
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

BASE_DIR    = Path(__file__).parent
MODEL_PATH  = (BASE_DIR / "runs" / "detect" / "runs"
               / "moroccan_plate_training" / "weights" / "best.pt")
IMAGES_DIR  = BASE_DIR / "images"

# Image à tester — modifiez ici
IMAGE_NAME  = "12k.jpg"
IMAGE_PATH  = IMAGES_DIR / IMAGE_NAME
OUTPUT_PATH = IMAGES_DIR / f"result_{IMAGE_NAME}"

FONT_PATH   = "C:/Windows/Fonts/arial.ttf"
FONT_SIZE   = 30
CONF_THRESH = 0.25

# ---------------------------------------------------------------------------
# INITIALISATION
# ---------------------------------------------------------------------------

def init_ocr() -> PaddleOCR:
    print("[INIT] Chargement PaddleOCR ...")
    ocr = PaddleOCR(
        use_angle_cls=False,
        lang="en",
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
# PRÉ-TRAITEMENTS — plusieurs variantes testées
# ---------------------------------------------------------------------------

def preprocess_v1_adaptive(img: np.ndarray) -> np.ndarray:
    """Seuillage adaptatif — bon pour texte sur fond variable."""
    gray     = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    clahe    = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)
    denoised = cv2.bilateralFilter(enhanced, 9, 75, 75)
    thresh   = cv2.adaptiveThreshold(
        denoised, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY, 15, 8)
    return cv2.cvtColor(thresh, cv2.COLOR_GRAY2BGR)


def preprocess_v2_otsu(img: np.ndarray) -> np.ndarray:
    """Seuillage Otsu — optimal pour plaque blanche/fond sombre."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    _, thresh = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return cv2.cvtColor(thresh, cv2.COLOR_GRAY2BGR)


def preprocess_v3_sharpen(img: np.ndarray) -> np.ndarray:
    """Netteté renforcée — bon quand les chiffres sont flous."""
    gray      = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    kernel    = np.array([[-1,-1,-1],[-1, 9,-1],[-1,-1,-1]])
    sharpened = cv2.filter2D(gray, -1, kernel)
    _, thresh = cv2.threshold(sharpened, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return cv2.cvtColor(thresh, cv2.COLOR_GRAY2BGR)


def resize_for_ocr(img: np.ndarray, target_height: int = 64) -> np.ndarray:
    """
    Redimensionne la plaque à une hauteur fixe.
    PaddleOCR performe mieux sur des images d'au moins 32px de hauteur.
    """
    h, w = img.shape[:2]
    if h < target_height:
        scale  = target_height / h
        new_w  = int(w * scale)
        img    = cv2.resize(img, (new_w, target_height), interpolation=cv2.INTER_CUBIC)
    return img

# ---------------------------------------------------------------------------
# OCR — DÉBOGAGE COMPLET + MULTI-ESSAIS
# ---------------------------------------------------------------------------

def extract_text_from_result(result) -> list[str]:
    """
    Extrait les textes depuis n'importe quel format de retour PaddleOCR.
    Gère tous les formats connus : dict, liste imbriquée, liste plate.
    """
    texts = []

    if result is None:
        return texts

    # ── Format nouvelle API : liste de dict ──────────────────────────────────
    # result = [{'rec_texts': ['78904', 'ه', '6'], 'rec_scores': [...], ...}]
    if isinstance(result, list) and len(result) > 0:
        first = result[0]

        if isinstance(first, dict):
            rec_texts  = first.get("rec_texts", [])
            rec_scores = first.get("rec_scores", [])
            for text, score in zip(rec_texts, rec_scores):
                t = str(text).strip()
                if t:
                    print(f"         fragment='{t}'  score={score:.2f}")
                    texts.append(t)
            return texts

        # ── Format ancienne API : liste de lignes ─────────────────────────
        # result = [ [[box, (texte, conf)], ...] ]
        if isinstance(first, list):
            for line in first:
                if line is None:
                    continue
                # Ligne = [points, (texte, conf)]
                if isinstance(line, (list, tuple)) and len(line) >= 2:
                    content = line[1]
                    if isinstance(content, (list, tuple)) and len(content) >= 1:
                        t = str(content[0]).strip()
                        score = float(content[1]) if len(content) >= 2 else 0.0
                        if t:
                            print(f"         fragment='{t}'  score={score:.2f}")
                            texts.append(t)
            return texts

        # ── Format ultra-simplifié : liste de strings ─────────────────────
        if isinstance(first, str):
            texts = [s.strip() for s in result if str(s).strip()]
            return texts

    return texts


def run_ocr(ocr: PaddleOCR, plate_crop_bgr: np.ndarray) -> str:
    """
    OCR robuste avec :
      1. Redimensionnement à hauteur minimale 64px
      2. Essai sur image brute (couleur)
      3. Essai sur image pré-traitée v1 (adaptatif)
      4. Essai sur image pré-traitée v2 (Otsu)
      5. Essai sur image pré-traitée v3 (sharpen)
    Retourne le résultat du premier essai concluant.
    """
    # Redimensionner pour améliorer la précision OCR
    plate_resized = resize_for_ocr(plate_crop_bgr, target_height=80)

    # Préparer les variantes à tester
    variants = [
        ("brute (couleur)",     plate_resized),
        ("Otsu",                preprocess_v2_otsu(plate_resized)),
        ("adaptatif",           preprocess_v1_adaptive(plate_resized)),
        ("sharpen",             preprocess_v3_sharpen(plate_resized)),
    ]

    use_predict = hasattr(ocr, "predict")

    for name, img_variant in variants:
        print(f"[OCR] Essai variante : {name} ...")
        try:
            if use_predict:
                result = ocr.predict(img_variant)
            else:
                result = ocr.ocr(img_variant, cls=False)

            # Débogage : affiche la structure brute reçue
            print(f"       type(result)={type(result)}")
            if result:
                print(f"       type(result[0])={type(result[0])}")

            texts = extract_text_from_result(result)

            if texts:
                full_text = " ".join(texts).strip()
                print(f"[OCR] ✅ Résultat ({name}) : '{full_text}'")
                return full_text
            else:
                print(f"[OCR]    Aucun texte sur cette variante.")

        except Exception as e:
            print(f"[OCR] ⚠️  Erreur variante '{name}' : {e}")

    print("[OCR] ❌ Toutes les variantes ont échoué.")
    return ""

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
        font = ImageFont.load_default()

    # Rectangle de détection
    draw.rectangle([(x1, y1), (x2, y2)], outline=(0, 220, 0), width=3)

    # Texte — affichage arabe correct via reshaper + bidi
    display_text = reshape_arabic(plate_text) if plate_text else "Non détecté"
    label        = f"{display_text}  ({conf:.0%})"

    bb = draw.textbbox((0, 0), label, font=font)
    tw, th = bb[2] - bb[0], bb[3] - bb[1]

    text_y = y1 - th - 10 if y1 - th - 10 > 0 else y2 + 6

    # Fond vert si texte lu, rouge si non détecté
    bg_color = (0, 220, 0) if plate_text else (220, 50, 50)
    draw.rectangle([(x1, text_y - 4), (x1 + tw + 10, text_y + th + 4)], fill=bg_color)
    draw.text((x1 + 5, text_y), label, font=font, fill=(255, 255, 255) if not plate_text else (0, 0, 0))

    return cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)

# ---------------------------------------------------------------------------
# PIPELINE PRINCIPAL
# ---------------------------------------------------------------------------

def process_image(image_path: Path, model: YOLO, ocr: PaddleOCR) -> str:
    if not image_path.exists():
        available = [f.name for f in IMAGES_DIR.glob("*") if f.is_file()]
        raise FileNotFoundError(
            f"❌ Image introuvable : {image_path}\n"
            f"   Disponibles : {available}"
        )

    image = cv2.imread(str(image_path))
    if image is None:
        raise ValueError(f"OpenCV ne peut pas lire : {image_path}")

    print(f"\n[INFO] Image : {image_path.name}  ({image.shape[1]}×{image.shape[0]} px)")

    # 1. Détection
    detection = detect_best_plate(model, image, CONF_THRESH)
    if detection is None:
        return ""
    x1, y1, x2, y2, conf = detection

    # 2. Recadrage avec marge
    h, w       = image.shape[:2]
    margin     = 5
    plate_crop = image[max(0,y1-margin):min(h,y2+margin),
                       max(0,x1-margin):min(w,x2+margin)]

    # Sauvegarde debug
    cv2.imwrite(str(IMAGES_DIR / f"debug_crop_{image_path.name}"), plate_crop)
    print(f"[DEBUG] Taille plaque recadrée : {plate_crop.shape[1]}×{plate_crop.shape[0]} px")

    # 3. OCR multi-variantes
    plate_text = run_ocr(ocr, plate_crop)

    # 4. Annotation
    annotated = draw_result(image, (x1, y1, x2, y2), plate_text, conf)
    cv2.imwrite(str(OUTPUT_PATH), annotated)
    print(f"[INFO] Résultat sauvegardé → images/result_{image_path.name}")

    cv2.imshow("ALPR — DPM_PROJECT", annotated)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

    return plate_text

# ---------------------------------------------------------------------------
# POINT D'ENTRÉE
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("=" * 58)
    print("  ALPR — Plaques Marocaines | DPM_PROJECT  v3")
    print("=" * 58)

    model = load_model(MODEL_PATH)
    ocr   = init_ocr()

    print(f"\n[MODE] Image → images/{IMAGE_NAME}")
    plate = process_image(IMAGE_PATH, model, ocr)
    print(f"\n{'✅' if plate else '❌'}  Plaque lue : {plate if plate else 'Non reconnue'}")
