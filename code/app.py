"""Silkworm Pupa Gender Detection Web App with timing measurements.

Place bestV8.pt in the same directory as this file, then run:
    python app.py
"""

import os
import time
import uuid
from flask import Flask, render_template, request, redirect, url_for, flash
from werkzeug.utils import secure_filename
from ultralytics import YOLO

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

app = Flask(__name__)
app.secret_key = os.environ.get("FLASK_SECRET_KEY", "change-this-development-secret")

UPLOAD_FOLDER = os.path.join(BASE_DIR, "static", "uploads")
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024  # 16 MB upload limit

ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "bmp", "webp"}

MODEL_PATH = os.path.join(BASE_DIR, "bestV8.pt")
if not os.path.isfile(MODEL_PATH):
    raise FileNotFoundError(
        f"YOLO model not found: {MODEL_PATH}\n"
        "Place bestV8.pt beside app.py or update MODEL_PATH."
    )

model = YOLO(MODEL_PATH)
print(f"Model loaded from: {MODEL_PATH}")


def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def render_page(**context):
    """Render the page and log total Flask handler time when available."""
    return render_template("index.html", **context)


@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "GET":
        return render_page()

    # This starts when Flask begins handling the POST request. Browser-side
    # end-to-end timing additionally includes transfer/network/page loading.
    request_start = time.perf_counter()

    if "image" not in request.files:
        flash("No file part in the request.", "error")
        return redirect(request.url)

    file = request.files["image"]
    if not file or file.filename == "":
        flash("No file selected. Please choose an image.", "error")
        return redirect(request.url)

    if not allowed_file(file.filename):
        flash("Invalid file format. Allowed: PNG, JPG, JPEG, BMP, WEBP.", "error")
        return redirect(request.url)

    # Use a unique filename to prevent simultaneous uploads overwriting each other.
    safe_name = secure_filename(file.filename)
    stem, extension = os.path.splitext(safe_name)
    filename = f"{stem}_{uuid.uuid4().hex[:8]}{extension.lower()}"
    filepath = os.path.join(app.config["UPLOAD_FOLDER"], filename)

    # 1. Save the uploaded file.
    save_start = time.perf_counter()
    file.save(filepath)
    save_time_ms = (time.perf_counter() - save_start) * 1000

    # 2. Run YOLO. This wall-clock value includes preprocessing, model execution,
    # and postprocessing performed inside model.predict().
    predict_start = time.perf_counter()
    results = model.predict(
        source=filepath,
        imgsz=640,
        conf=0.25,
        verbose=False,
    )
    predict_wall_ms = (time.perf_counter() - predict_start) * 1000

    result = results[0]
    speed = getattr(result, "speed", {}) or {}
    preprocess_ms = float(speed.get("preprocess", 0.0))
    model_inference_ms = float(speed.get("inference", 0.0))
    postprocess_ms = float(speed.get("postprocess", 0.0))

    # 3. Extract the highest-confidence detection.
    extraction_start = time.perf_counter()
    if result.boxes is None or len(result.boxes) == 0:
        predicted_class = "No detection"
        confidence_pct = 0.0
    else:
        best_index = int(result.boxes.conf.argmax().item())
        class_id = int(result.boxes.cls[best_index].item())
        predicted_class = result.names[class_id]
        confidence_pct = round(float(result.boxes.conf[best_index].item()) * 100, 2)
    extraction_time_ms = (time.perf_counter() - extraction_start) * 1000

    image_url = url_for("static", filename=f"uploads/{filename}")
    backend_time_ms = (time.perf_counter() - request_start) * 1000

    # Timing report in the terminal for each successful prediction.
    print("\n========== PUPA CLASSIFICATION TIMING ==========")
    print(f"Saved file:                 {filename}")
    print(f"File saving:                {save_time_ms:.2f} ms")
    print(f"YOLO predict() wall time:   {predict_wall_ms:.2f} ms")
    print(f"  YOLO preprocessing:       {preprocess_ms:.2f} ms")
    print(f"  YOLO model inference:     {model_inference_ms:.2f} ms")
    print(f"  YOLO postprocessing:      {postprocess_ms:.2f} ms")
    print(f"Result extraction:          {extraction_time_ms:.2f} ms")
    print(f"Backend processing total:   {backend_time_ms:.2f} ms")
    print("Note: backend total excludes browser/network upload and page rendering.")
    print("================================================\n")

    return render_page(
        image_url=image_url,
        predicted_class=predicted_class,
        confidence=confidence_pct,
        save_time_ms=round(save_time_ms, 2),
        predict_wall_ms=round(predict_wall_ms, 2),
        preprocess_ms=round(preprocess_ms, 2),
        model_inference_ms=round(model_inference_ms, 2),
        postprocess_ms=round(postprocess_ms, 2),
        extraction_time_ms=round(extraction_time_ms, 2),
        backend_time_ms=round(backend_time_ms, 2),
    )


@app.errorhandler(413)
def file_too_large(_error):
    flash("Image is too large. Maximum upload size is 16 MB.", "error")
    return redirect(url_for("index")), 303


if __name__ == "__main__":
    print("Starting Pupa Classification Server...")
    print("Open http://127.0.0.1:5000 in your browser")
    # debug=False avoids Flask's reloader loading the model in a second process.
    app.run(debug=False, host="127.0.0.1", port=5000)
