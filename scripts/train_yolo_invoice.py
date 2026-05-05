from ultralytics import YOLO

model = YOLO("yolo26x.pt")

model.train(
    data="data_train_yolo/data.yaml",
    model="yolo26x.pt",
    imgsz=1024,
    epochs=150,
    batch=16,
    device=0,
    project="runs/detect",
    name="invoice_yolo26x" \
    "",
)
