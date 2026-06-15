from flask import Flask, render_template, request, url_for, redirect, flash
from ultralytics import YOLO
import pandas as pd
import os
import uuid
import cv2
import numpy as np
import mysql.connector

app = Flask(__name__, static_folder="uploads")

app = Flask(__name__, static_folder="uploads")
app.secret_key = "secret123"

db = mysql.connector.connect(
    host="localhost",
    user="root",
    password="manisha@2003",
    database="beach_waste"
)

cursor = db.cursor()

# ✅ Use pretrained YOLO
model = YOLO("yolov8m.pt")

UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# ✅ Mapping YOLO labels → Waste categories
waste_mapping = {

    # Plastic
    "bottle": "plastic",
    "cup": "plastic",
    "bowl": "plastic",
    "toothbrush": "plastic",
    "cell phone": "plastic",
    "remote": "plastic",
    "keyboard": "plastic",
    "mouse": "plastic",

    # Metal
    "can": "metal",
    "knife": "metal",
    "spoon": "metal",
    "fork": "metal",

    # Glass
    "wine glass": "glass",

    # Paper
    "book": "paper",

    # Organic
    "banana": "organic",
    "apple": "organic",
    "orange": "organic",
    "sandwich": "organic",

    # Bags
    "backpack": "bag",
    "handbag": "bag"
}

biodegradable = ["organic", "paper"]
non_biodegradable = ["plastic", "metal", "glass", "bag"]



# ✅ NEW: CLEANLINESS FUNCTION
def calculate_cleanliness(img):
    total_area = img.shape[0] * img.shape[1]

    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    # Detect bright plastic-like regions
    lower = (0, 0, 120)
    upper = (180, 80, 255)

    mask = cv2.inRange(hsv, lower, upper)
    waste_pixels = cv2.countNonZero(mask)

    waste_ratio = waste_pixels / total_area

    waste_percent = round(waste_ratio * 100, 2)
    clean_percent = round(100 - waste_percent, 2)

    return waste_percent, clean_percent


@app.route("/", methods=["GET", "POST"])
def index():
    table = None
    summary = None
    image_url = None
    waste_percent = None
    clean_percent = None

    labels = []
    values = []

    if request.method == "POST":
        file = request.files.get("image")

        if file and file.filename != "":
            filename = str(uuid.uuid4()) + ".jpg"
            input_path = os.path.join(UPLOAD_FOLDER, filename)
            file.save(input_path)

            img = cv2.imread(input_path)

            results = model(input_path, conf=0.25, iou=0.45, imgsz=960)

            counts = {}

            # 🔥 YOLO DETECTION
            for r in results:
                for box in r.boxes:

                    conf = float(box.conf[0])
                    if conf < 0.25:
                        continue

                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    cls_id = int(box.cls[0])
                    label = model.names[cls_id]

                    if label not in waste_mapping:
                        continue

                    waste_type = waste_mapping[label]

                    counts[waste_type] = counts.get(waste_type, 0) + 1

                    cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 255), 2)
                    cv2.putText(
                        img,
                        f"{waste_type} {conf:.2f}",
                        (x1, y1 - 5),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (0, 0, 255),
                        2,
                    )

            # 🔥 FALLBACK
            total_detected = sum(counts.values())

            if total_detected < 3:
                hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

                lower_plastic = (0, 0, 120)
                upper_plastic = (180, 80, 255)
                mask_plastic = cv2.inRange(hsv, lower_plastic, upper_plastic)

                plastic_ratio = cv2.countNonZero(mask_plastic) / (img.shape[0] * img.shape[1])

                if plastic_ratio > 0.05:
                    extra = int(plastic_ratio * 10)
                    counts["plastic"] = counts.get("plastic", 0) + extra

                lower_org = (25, 40, 40)
                upper_org = (90, 255, 255)
                mask_org = cv2.inRange(hsv, lower_org, upper_org)

                org_ratio = cv2.countNonZero(mask_org) / (img.shape[0] * img.shape[1])

                if org_ratio > 0.05:
                    extra = int(org_ratio * 5)
                    counts["organic"] = counts.get("organic", 0) + extra

            # ✅ NEW: CLEANLINESS CALCULATION
            waste_percent, clean_percent = calculate_cleanliness(img)

            # TABLE
            if counts:
                df = pd.DataFrame(list(counts.items()), columns=["Waste Type", "Count"])
                labels = list(counts.keys())
                values = list(counts.values())
                table = df.to_html(classes="table table-bordered", index=False)
            else:
                table = "<h3>No recognizable waste detected</h3>"

            # SUMMARY
            bio = sum(counts.get(x, 0) for x in biodegradable)
            nonbio = sum(counts.get(x, 0) for x in non_biodegradable)

            summary_df = pd.DataFrame([
                ["Biodegradable", bio],
                ["Non-Biodegradable", nonbio]
            ], columns=["Category", "Total"])

            summary = summary_df.to_html(classes="table table-bordered", index=False)

            # SAVE IMAGE
            output_name = str(uuid.uuid4()) + ".jpg"
            output_path = os.path.join(UPLOAD_FOLDER, output_name)
            cv2.imwrite(output_path, img)

            image_url = url_for("static", filename=output_name)

    return render_template(
        "index.html",
        table=table,
        summary=summary,
        image=image_url,
        waste_percent=waste_percent,
        clean_percent=clean_percent,
        labels=labels,
        values=values
    )


@app.route("/complaint", methods=["GET", "POST"])
def complaint():
    if request.method == "POST":
        image = request.files["image"]
        description = request.form["description"]
        location = request.form["location"]

        filename = str(uuid.uuid4()) + ".jpg"
        path = os.path.join(UPLOAD_FOLDER, filename)
        image.save(path)

        query = "INSERT INTO complaints (image, description, location) VALUES (%s, %s, %s)"
        values = (filename, description, location)

        cursor.execute(query, values)
        db.commit()

        flash("Complaint Submitted Successfully ✅")
        return redirect(url_for("complaint"))
    return render_template("complaint.html")

@app.route("/admin")
def admin():
    cursor.execute("SELECT * FROM complaints ORDER BY id DESC")
    data = cursor.fetchall()

    return render_template("admin.html", complaints=data)

if __name__ == "__main__":
    app.run(debug=True)