import cv2
import numpy as np
import re
from ultralytics import YOLO
from paddleocr import PaddleOCR
from PIL import Image, ImageDraw, ImageFont
import arabic_reshaper
from bidi.algorithm import get_display

# 1) تحميل الموديلات
# YOLO للـ Detection
model = YOLO("runs/detect/runs/moroccan_plate_training/weights/best.pt")

# إعداد PaddleOCR (التعديل هنا)
# استعملنا use_textline_orientation=True فـ البداية باش نهنيو راسنا من cls=True فـ القراءة
ocr_model = PaddleOCR(use_textline_orientation=True, lang='ar')

# 2) قراءة الصورة
image_path = "images/12k.jpg"
image = cv2.imread(image_path)

if image is None:
    print("Image non trouvée !")
    exit()

# 3) الـ Detection
results = model(image, conf=0.5)
if len(results[0].boxes) == 0:
    print("Aucune plaque détectée.")
    exit()

# اختيار أحسن Box
confs = results[0].boxes.conf.cpu().numpy()
best_idx = np.argmax(confs)
box = results[0].boxes.xyxy[best_idx].cpu().numpy()
x1, y1, x2, y2 = map(int, box)

# 4) Crop & Preprocessing
plate_crop = image[y1:y2, x1:x2]
gray = cv2.cvtColor(plate_crop, cv2.COLOR_BGR2GRAY)
resized = cv2.resize(gray, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)

# 5) القراءة بـ PaddleOCR (استعمال predict مباشرة)
# حيدنا cls=True باش ما يبقاش الـ TypeError
result = ocr_model.predict(resized)

detected_text = ""
if result and result[0]:
    # استخراج النص من الهيكل ديال PaddleOCR
    # النتيجة غالبا كتكون عبارة عن لستة فيها [box, (text, confidence)]
    parts = [line[1][0] for line in result[0]]
    detected_text = " ".join(parts)

# تنظيف النص (الترقيم المغربي)
clean_text = re.sub(r'[^\u0600-\u06FF0-9\s|/-]', '', detected_text)

# 6) الرسم بـ Pillow
img_pil = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
draw = ImageDraw.Draw(img_pil)
font = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 35)

reshaped_text = arabic_reshaper.reshape(clean_text)
bidi_text = get_display(reshaped_text)

draw.rectangle([x1, y1, x2, y2], outline=(0, 255, 0), width=3)
draw.text((x1, y1 - 45), bidi_text, font=font, fill=(0, 255, 0))

final_image = cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)

# 7) العرض
cv2.imshow("Resultat Final PaddleOCR", final_image)
cv2.waitKey(0)
cv2.destroyAllWindows()