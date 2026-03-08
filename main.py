import cv2
import matplotlib.pyplot as plt
import easyocr
from ultralytics import YOLO


image = cv2.imread("images/12k.jpg")   

if image is None:
    print("Image non trouvée")
else:
    
    model = YOLO("yolo11n.pt")   

    # Détection
    results = model(image)

    boxes = results[0].boxes.xyxy.cpu().numpy()

    if len(boxes) == 0:
        print("Aucune plaque détectée")
    else:
        # نختارو أول plaque détectée
        x1, y1, x2, y2 = map(int, boxes[0])
        plate_crop = image[y1:y2, x1:x2]

        if plate_crop.size == 0:
            print("Le crop détecté est vide")
        else:
            # Afficher la plaque détectée
            plt.imshow(cv2.cvtColor(plate_crop, cv2.COLOR_BGR2RGB))
            plt.axis("off")
            plt.show()

            # Prétraitement pour OCR
            gray = cv2.cvtColor(plate_crop, cv2.COLOR_BGR2GRAY)

            # OCR
            reader = easyocr.Reader(['en', 'ar'])
            result = reader.readtext(gray)

            print("Résultat OCR :")
            for item in result:
                print(item[1])

            # Afficher image avec bounding box
            annotated = results[0].plot()
            plt.figure(figsize=(8, 6))
            plt.imshow(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB))
            plt.axis("off")
            plt.show()