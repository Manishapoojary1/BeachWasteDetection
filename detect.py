from ultralytics import YOLO
import cv2
import pandas as pd

# load trained model
model = YOLO("runs/detect/train-3/weights/best.pt")

image_path = "test.jpg"  # give your image

results = model(image_path)

counts = {}

for r in results:
    for box in r.boxes:
        cls_id = int(box.cls[0])
        label = model.names[cls_id]
        counts[label] = counts.get(label, 0) + 1

# print table
df = pd.DataFrame(list(counts.items()), columns=["Waste Type", "Count"])
print(df)

# show image
img = results[0].plot()
cv2.imshow("Detection", img)
cv2.waitKey(0)