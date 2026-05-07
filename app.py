from flask import Flask, render_template, request
import tensorflow as tf
import numpy as np
from PIL import Image
import os, json, threading
import pyttsx3
from werkzeug.utils import secure_filename

app = Flask(__name__)

# Load model & labels
model = tf.keras.models.load_model("model/roadsign85_model.h5")
with open("model/class_indices.json") as f:
    class_indices = json.load(f)
labels = {int(v): k for k, v in class_indices.items()}

UPLOAD_FOLDER = "static/uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "bmp"}

def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS

def speak(text):
    def run():
        engine = pyttsx3.init()
        engine.say(text)
        engine.runAndWait()
        engine.stop()
    threading.Thread(target=run).start()

@app.route("/", methods=["GET", "POST"])
def index():
    prediction = ""
    filename = ""
    if request.method == "POST":
        file = request.files["image"]
        if file and allowed_file(file.filename):
            filename = secure_filename(file.filename)
            path = os.path.join(UPLOAD_FOLDER, filename)
            file.save(path)

            img = Image.open(path).convert("RGB").resize((64, 64))
            img = np.array(img) / 255.0
            img = np.expand_dims(img, axis=0)

            result = model.predict(img)
            class_id = int(np.argmax(result))
            confidence = np.max(result) * 100

            prediction = f"{labels[class_id]} ({confidence:.2f}%)"
            speak(f"This sign is {labels[class_id]}")
        else:
            prediction = "Invalid file type!"

    return render_template("index.html", prediction=prediction, filename=filename)

if __name__ == "__main__":
    app.run(debug=True, threaded=True)
