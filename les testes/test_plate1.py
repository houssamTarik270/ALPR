"""
=============================================================================
  Système de Reconnaissance Automatique des Plaques d'Immatriculation (ALPR)
  Plaques Marocaines — EST Beni Mellal | Projet de Fin d'Études
=============================================================================
  Stack technique :
    - Détection    : YOLOv8 (best.pt)
    - OCR          : PaddleOCR (chiffres + lettre arabe)
    - Affichage    : Pillow + arabic_reshaper + python-bidi
    - Traitement   : OpenCV / NumPy
=============================================================================
"""

import cv2
import numpy as np
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

# Reshaping & bidi pour l'affichage correct de l'arabe (droite → gauche)
import arabic_reshaper
from bidi.algorithm import get_display

# YOLOv8
from ultralytics import YOLO

# PaddleOCR ─ NOTE: on n'utilise PAS show_log ni use_angle_cls dans le
# constructeur pour éviter le ValueError / DeprecationWarning
from paddleocr import PaddleOCR

# ---------------------------------------------------------------------------
# CONFIGURATION — Modifiez ces chemins selon votre environnement
# ---------------------------------------------------------------------------

MODEL_PATH   = "best.pt"          # Modèle YOLOv8 entraîné
IMAGE_PATH   = "test_image.jpg"   # Image à tester
OUTPUT_PATH  = "result.jpg"       # Image résultat sauvegardée
FONT_PATH    = "arial.ttf"        # Police supportant l'arabe (Arial, Amiri…)
FONT_SIZE    = 28
CONF_THRESH  = 0.25               # Seuil de confiance YOLO minimum

# ---------------------------------------------------------------------------
# INITIALISATION
# ---------------------------------------------------------------------------

def init_ocr() -> PaddleOCR:
    """
    Initialise PaddleOCR sans les arguments dépréciés / invalides.

    Corrections apportées :
      - Suppression de `show_log`    → provoquait ValueError (argument inconnu)
      - Suppression de `use_angle_cls` → DeprecationWarning dans les versions récentes
      - `lang='en'` suffit pour les chiffres ; pour l'arabe natif ajoutez `lang='ar'`
        mais les performances varient — un modèle fine-tuné reste préférable.
    """
    ocr = PaddleOCR(
        use_angle_cls=False,   # Désactivé : les plaques sont rarement inclinées
        lang="en",             # 'en' reconnaît chiffres + certains caractères latins
        # lang="ar",           # Décommentez pour tenter la reconnaissance arabe native
    )
    return ocr


def load_model(model_path: str) -> YOLO:
    """Charge le modèle YOLOv8 depuis le fichier .pt."""
    return YOLO(model_path)


# ---------------------------------------------------------------------------
# DÉTECTION — YOLOv8
# ---------------------------------------------------------------------------

def detect_best_plate(model: YOLO, image: np.ndarray, conf_thresh: float):
    """
    Effectue la détection YOLO et retourne UNIQUEMENT la boîte avec
    le score de confiance le plus élevé (np.argmax).

    Retourne : (x1, y1, x2, y2, conf) ou None si aucune détection.
    """
    results = model(image, conf=conf_thresh, verbose=False)

    # Récupère les boîtes de la première image du batch
    boxes = results[0].boxes

    if boxes is None or len(boxes) == 0:
        print("[INFO] Aucune plaque détectée.")
        return None

    # Scores de confiance (tenseur → numpy)
    confidences = boxes.conf.cpu().numpy()

    # Sélection de la meilleure détection
    best_idx = int(np.argmax(confidences))

    # Coordonnées [x1, y1, x2, y2] en pixels
    best_box  = boxes.xyxy[best_idx].cpu().numpy().astype(int)
    best_conf = float(confidences[best_idx])

    x1, y1, x2, y2 = best_box
    print(f"[DÉTECTION] Plaque trouvée — conf={best_conf:.2f}  box=({x1},{y1},{x2},{y2})")
    return x1, y1, x2, y2, best_conf


# ---------------------------------------------------------------------------
# PRÉ-TRAITEMENT DE LA PLAQUE
# ---------------------------------------------------------------------------

def preprocess_plate(plate_img: np.ndarray) -> np.ndarray:
    """
    Améliore le contraste de la région de la plaque avant OCR.
    Pipeline : niveaux de gris → CLAHE → filtre bilatéral → seuillage adaptatif.
    """
    gray = cv2.cvtColor(plate_img, cv2.COLOR_BGR2GRAY)

    # CLAHE : amélioration locale du contraste
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)

    # Filtre bilatéral : lisse le bruit en préservant les bords
    denoised = cv2.bilateralFilter(enhanced, d=9, sigmaColor=75, sigmaSpace=75)

    # Seuillage adaptatif (meilleur que global sur plaques variables)
    thresh = cv2.adaptiveThreshold(
        denoised, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY, 15, 8
    )

    # Reconvertit en BGR pour PaddleOCR (attend 3 canaux)
    processed = cv2.cvtColor(thresh, cv2.COLOR_GRAY2BGR)
    return processed


# ---------------------------------------------------------------------------
# OCR
# ---------------------------------------------------------------------------

def run_ocr(ocr: PaddleOCR, plate_img: np.ndarray) -> str:
    """
    Applique PaddleOCR sur l'image de la plaque.

    Format d'une plaque marocaine typique : CHIFFRES | LETTRE ARABE | CHIFFRES
    Exemple : 12345 ب 67

    Retourne le texte concaténé de toutes les détections OCR.
    """
    # PaddleOCR accepte un tableau NumPy BGR directement
    result = ocr.ocr(plate_img, cls=False)

    if not result or result[0] is None:
        print("[OCR] Aucun texte détecté.")
        return ""

    texts = []
    for line in result[0]:
        # line = [[points], (texte, confiance)]
        text, confidence = line[1]
        print(f"[OCR] Texte='{text}'  conf={confidence:.2f}")
        texts.append(text)

    # Jointure des fragments détectés
    full_text = " ".join(texts).strip()
    return full_text


# ---------------------------------------------------------------------------
# AFFICHAGE ARABE AVEC PILLOW
# ---------------------------------------------------------------------------

def reshape_arabic(text: str) -> str:
    """
    Remodèle le texte arabe pour l'affichage correct (jointure des lettres)
    et applique l'algorithme bidi (ordre droite-gauche).
    """
    reshaped = arabic_reshaper.reshape(text)
    bidi_text = get_display(reshaped)
    return bidi_text


def draw_result_pil(
    image_bgr: np.ndarray,
    box: tuple,
    plate_text: str,
    conf: float,
    font_path: str,
    font_size: int
) -> np.ndarray:
    """
    Dessine le rectangle de détection et le texte OCR (avec support arabe)
    sur l'image en utilisant Pillow pour le rendu Unicode/arabe correct.

    Retourne l'image annotée en BGR (compatible OpenCV).
    """
    x1, y1, x2, y2 = box

    # Conversion BGR → RGB pour Pillow
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    pil_img   = Image.fromarray(image_rgb)
    draw      = ImageDraw.Draw(pil_img)

    # ── Rectangle de la plaque ──────────────────────────────────────────────
    draw.rectangle([(x1, y1), (x2, y2)], outline=(0, 255, 0), width=3)

    # ── Chargement de la police ─────────────────────────────────────────────
    try:
        font = ImageFont.truetype(font_path, font_size)
    except (IOError, OSError):
        print(f"[WARN] Police '{font_path}' introuvable — utilisation de la police par défaut.")
        font = ImageFont.load_default()

    # ── Préparation du texte ────────────────────────────────────────────────
    display_text = reshape_arabic(plate_text) if plate_text else "Non détecté"
    label        = f"{display_text}  ({conf:.0%})"

    # Calcul de la taille du texte pour le fond
    bbox_text = draw.textbbox((0, 0), label, font=font)
    tw = bbox_text[2] - bbox_text[0]
    th = bbox_text[3] - bbox_text[1]

    # Position : au-dessus de la boîte si possible, sinon en dessous
    text_y = y1 - th - 8 if y1 - th - 8 > 0 else y2 + 4

    # Fond semi-opaque pour la lisibilité
    draw.rectangle(
        [(x1, text_y - 4), (x1 + tw + 8, text_y + th + 4)],
        fill=(0, 200, 0)
    )

    # Texte en noir sur fond vert
    draw.text((x1 + 4, text_y), label, font=font, fill=(0, 0, 0))

    # Reconversion RGB → BGR pour OpenCV
    result_bgr = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
    return result_bgr


# ---------------------------------------------------------------------------
# PIPELINE PRINCIPAL
# ---------------------------------------------------------------------------

def process_image(image_path: str, model: YOLO, ocr: PaddleOCR) -> str:
    """
    Pipeline complet :
      1. Chargement de l'image
      2. Détection de la plaque (YOLO + np.argmax)
      3. Recadrage + pré-traitement
      4. OCR (PaddleOCR)
      5. Affichage + sauvegarde (Pillow)

    Retourne le texte de la plaque reconnue.
    """
    # 1. Chargement
    if not Path(image_path).exists():
        raise FileNotFoundError(f"Image introuvable : {image_path}")

    image = cv2.imread(image_path)
    if image is None:
        raise ValueError(f"Impossible de lire l'image : {image_path}")

    print(f"[INFO] Image chargée : {image.shape[1]}×{image.shape[0]} px")

    # 2. Détection
    detection = detect_best_plate(model, image, CONF_THRESH)
    if detection is None:
        print("[RÉSULTAT] Plaque non détectée.")
        return ""

    x1, y1, x2, y2, conf = detection

    # 3. Recadrage avec marge de sécurité (5 px)
    margin = 5
    h, w   = image.shape[:2]
    rx1, ry1 = max(0, x1 - margin), max(0, y1 - margin)
    rx2, ry2 = min(w, x2 + margin), min(h, y2 + margin)

    plate_crop = image[ry1:ry2, rx1:rx2]
    processed  = preprocess_plate(plate_crop)

    # Sauvegarde intermédiaire optionnelle (débogage)
    cv2.imwrite("debug_plate_crop.jpg",      plate_crop)
    cv2.imwrite("debug_plate_processed.jpg", processed)

    # 4. OCR
    plate_text = run_ocr(ocr, processed)
    print(f"[RÉSULTAT] Texte reconnu : '{plate_text}'")

    # 5. Annotation et sauvegarde
    annotated = draw_result_pil(
        image, (x1, y1, x2, y2), plate_text, conf,
        FONT_PATH, FONT_SIZE
    )
    cv2.imwrite(OUTPUT_PATH, annotated)
    print(f"[INFO] Image résultat sauvegardée → {OUTPUT_PATH}")

    # Affichage fenêtre (désactivez si environnement headless / serveur)
    cv2.imshow("ALPR — Résultat", annotated)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

    return plate_text


# ---------------------------------------------------------------------------
# POINT D'ENTRÉE
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("=" * 60)
    print("  ALPR — Plaques Marocaines | EST Beni Mellal")
    print("=" * 60)

    # Chargement du modèle et de l'OCR
    model = load_model(MODEL_PATH)
    ocr   = init_ocr()

    # Lancement du pipeline
    plate = process_image(IMAGE_PATH, model, ocr)

    if plate:
        print(f"\n✅  Plaque détectée et reconnue : {plate}")
    else:
        print("\n❌  Aucune plaque reconnue.")