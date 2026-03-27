from flask import Flask, render_template, request, jsonify
from tensorflow.keras.models import load_model
import numpy as np
import cv2
import base64

app = Flask(__name__)

# Load trained model
model = load_model("currency_model.h5")

# IMPORTANT: Must match training class order
class_names = ["10", "20", "200", "50"]

total_amount = 0
last_detected = None   # Prevent repeated addition


# ---------------- HOME ROUTE ----------------
@app.route("/")
def home():
    return render_template("index.html")


# ---------------- PREDICTION ROUTE ----------------
@app.route("/predict", methods=["POST"])
def predict():
    global total_amount, last_detected

    data = request.get_json()
    image_data = data["image"]

    # Decode base64 image
    encoded_data = image_data.split(",")[1]
    nparr = np.frombuffer(base64.b64decode(encoded_data), np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    # Resize EXACTLY like training (224x224)
    img = cv2.resize(img, (224, 224))

    # Normalize
    img = img / 255.0

    # Reshape
    img = np.reshape(img, (1, 224, 224, 3))

    # Predict
    prediction = model.predict(img, verbose=0)
    confidence = float(np.max(prediction))
    class_index = np.argmax(prediction)

    print("Prediction Raw:", prediction)
    print("Confidence:", confidence)

    # Confidence threshold
    if confidence < 0.80:
        last_detected = None
        return jsonify({
            "prediction": "No currency detected",
            "total": total_amount
        })

    detected_value = int(class_names[class_index])

    # Add only if new note detected
    if last_detected != detected_value:
        total_amount += detected_value
        last_detected = detected_value

    return jsonify({
        "prediction": f"{detected_value} Rupees",
        "confidence": round(confidence * 100, 2),
        "total": total_amount
    })


# ---------------- RESET ROUTE ----------------
@app.route("/reset", methods=["POST"])
def reset():
    global total_amount, last_detected
    total_amount = 0
    last_detected = None
    return jsonify({"total": total_amount})


# ---------------- RUN APP ----------------
if __name__ == "__main__":
    app.run(debug=True)
