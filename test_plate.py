import cv2
import numpy as np
from google import genai  # المكتبة الرسمية والجديدة
from PIL import Image, ImageDraw, ImageFont
from ultralytics import YOLO
import arabic_reshaper
from bidi.algorithm import get_display

# ===========================================================================
# 1) الإعدادات (حط هنا أي مسار بغيتي)
# ===========================================================================
API_KEY = "AIzaSyCpwe0cCPWkVAM3Hmc9Xd0AK2NiXd8O2_I"
IMAGE_PATH = "images/123.jpg"  # ← حط هنا أي تصويرة بغيتي دبا وغاتخدم بسلام
YOLO_MODEL_PATH = "runs/detect/runs/moroccan_plate_training/weights/best.pt"

# تهيئة العميل الجديد للـ GenAI SDK
client = genai.Client(api_key=API_KEY)

# ===========================================================================
# 2) دالة القراءة الذكية بـ Gemini 2.5
# ===========================================================================
def recognize_with_gemini(plate_crop_bgr) -> tuple[str, float]:
    try:
        # تحويل القصة لـ PIL RGB
        color_coverted = cv2.cvtColor(plate_crop_bgr, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(color_coverted)
        
        prompt = (
            "Tu es un système ALPR expert. Extrais uniquement le texte de la plaque "
            "d'immatriculation marocaine présente sur cette image. Le format doit être strictement "
            "comme ceci : Chiffres | Lettre arabe | Chiffre (Exemple: 23242 | أ | 55). "
            "Ne donne aucune autre phrase ni explication."
        )
        
        response = client.models.generate_content(
            model='gemini-2.5-flash',
            contents=[prompt, pil_img]
        )
        text_result = response.text.strip()
        print(f"[Gemini OCR] ✅ la détection réeusit : '{text_result}'")
        return text_result, 0.99
    except Exception as e:
        print(f"[Gemini OCR] ⚠️ تعذر الاتصال أو القراءة: {e}")
        return "Erreur connection", 0.0

# ===========================================================================
# 3) الـ Pipeline الرئيسي (مؤمن بالكامل ضد الأخطاء)
# ===========================================================================
if __name__ == "__main__":
    print(f"[INFO] جاري قراءة الصورة: {IMAGE_PATH}")
    image = cv2.imread(IMAGE_PATH)
    
    if image is None:
        print(f"❌ خطأ قاسي: مالقيتش كاع التصويرة فـ هاد العنوان '{IMAGE_PATH}'. تأكد من المسار والسمية.")
        exit()

    print("[INFO] جاري تحميل موديل YOLO...")
    model = YOLO(YOLO_MODEL_PATH)
    
    print("[INFO] جاري فحص الصورة...")
    results = model(image, conf=0.4)
    
    # تحضير الصورة للرسم (سواء لقى البلاكة أو مالقاهاش)
    img_pil = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(img_pil)
    
    try:
        font = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 35)
    except:
        font = ImageFont.load_default()

    # فحص واش YOLO لقى شي مربع (Box)
    if not results[0].boxes:
        print("⚠️ تنبيه: YOLO مالقا حتى شي ماتريكول ف هاد التصويرة بالظبط.")
        # رسم رسالة تحذيرية فوق التصويرة بلا ما يتكراشا الكود
        draw.text((20, 20), "Aucune plaque detectee (YOLO)", font=font, fill=(0, 0, 255))
    else:
        # إيلا لقى البلاكة، كيكمل السيناريو عادي
        best_idx = np.argmax(results[0].boxes.conf.cpu().numpy())
        box = results[0].boxes.xyxy[best_idx].cpu().numpy()
        x1, y1, x2, y2 = map(int, box)

        # تقطيع آمن كيحترم أبعاد الصورة (Padding)
        p = 10
        h_img, w_img = image.shape[:2]
        crop_x1, crop_y1 = max(0, x1-p), max(0, y1-p)
        crop_x2, crop_y2 = min(w_img, x2+p), min(h_img, y2+p)
        
        plate_crop = image[crop_y1:crop_y2, crop_x1:crop_x2]

        if plate_crop.size > 0:
            print("[INFO] جاري إرسال البلاكة لـ Gemini 2.5...")
            detected_text, _ = recognize_with_gemini(plate_crop)
        else:
            detected_text = "Crop Error"

        # معالجة النص العربي للرسم
        reshaped_text = arabic_reshaper.reshape(detected_text if detected_text else "Non reconnu")
        bidi_text = get_display(reshaped_text)

        # رسم المربع الأخضر والنص المستخرج
        draw.rectangle([x1, y1, x2, y2], outline=(0, 255, 0), width=4)
        draw.text((x1, max(10, y1 - 45)), bidi_text, font=font, fill=(0, 255, 0))

    # عرض النتيجة النهائية دائماً كيفما كانت النتيجة
    final_res = cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)
    cv2.imshow("ALPR Robust System - Houssam Tarik", final_res)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
   