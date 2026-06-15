from ultralytics import YOLO

# use medium model (better detection)
model = YOLO("yolov8m.pt")

model.train(
    data="data.yaml",
    epochs=80,          # single run
    imgsz=640,
    batch=4,            # safe for CPU
    patience=20,        # stops early if no improvement

    # 🔥 IMPORTANT FOR SMALL OBJECTS
    close_mosaic=0,
    degrees=10,
    translate=0.1,
    scale=0.5,
    shear=2,
    flipud=0.0,
    fliplr=0.5,

    # improves detection
    box=7.5,
    cls=0.5,
    dfl=1.5
)