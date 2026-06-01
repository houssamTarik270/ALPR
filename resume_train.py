from ultralytics import YOLO

model = YOLO("runs/detect/runs/moroccan_plate_training/weights/last.pt")
model.train(resume=True)