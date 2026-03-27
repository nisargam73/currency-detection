import cv2
import numpy as np
import pyttsx3
from tensorflow.keras.models import load_model
import time

# -------------------------
# LOAD MODEL
# -------------------------
model = load_model("currency_model.h5")

class_names = ["10", "20", "200", "50"]

# -------------------------
# VOICE ENGINE
# -------------------------
engine = pyttsx3.init()
engine.setProperty('rate', 150)

def speak(text):
    engine.say(text)
    engine.runAndWait()

# -------------------------
# CAMERA
# -------------------------
cap = cv2.VideoCapture(0)

last_detected = ""
last_time = 0
cooldown = 3  # seconds before counting same note again
total_money = 0

print("Press Q to Quit")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    img = cv2.resize(frame, (224, 224))
    img = img / 255.0
    img = np.expand_dims(img, axis=0)

    prediction = model.predict(img, verbose=0)
    confidence = np.max(prediction)
    class_id = np.argmax(prediction)

    current_time = time.time()

    if confidence > 0.80:   # slightly reduced threshold
        detected_note = class_names[class_id]
        display_text = f"{detected_note} Rupees"

        cv2.putText(frame, display_text,
                    (50, 50),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 255, 0),
                    2)

        # Add money only after cooldown
        if (detected_note != last_detected) or (current_time - last_time > cooldown):

            total_money += int(detected_note)
            speak(display_text)

            last_detected = detected_note
            last_time = current_time

    else:
        cv2.putText(frame,
                    "No Currency Detected",
                    (50, 50),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 0, 255),
                    2)

    # Show Total
    cv2.putText(frame,
                f"Total: ₹{total_money}",
                (50, 100),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (255, 0, 0),
                2)

    cv2.imshow("Currency Scanner", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
