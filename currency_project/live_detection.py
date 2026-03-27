import cv2
import numpy as np
import pyttsx3
from tensorflow.keras.models import load_model

model = load_model("currency_model.keras")

engine = pyttsx3.init()

classes = ['10', '20', '200', '50', '500', 'background']


cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Camera not detected")
    exit()

total_amount = 0
note_detected = False

print("Press Q to quit | Press R to reset")

while True:

    ret, frame = cap.read()
    if not ret:
        break

    img = cv2.resize(frame, (224, 224))
    img = img / 255.0
    img = np.reshape(img, (1, 224, 224, 3))

    prediction = model.predict(img, verbose=0)
    confidence = np.max(prediction)
    predicted_class = classes[np.argmax(prediction)]
    print(" Raw Prediction:", prediction)
    prediction = model.predict(img, verbose=0)
    print("Prediction:", prediction)
 
    confidence = np.max(prediction)
    predicted_class = classes[np.argmax(prediction)]



    if confidence > 0.90 and predicted_class != "background":


        cv2.putText(frame,
                    f"Detected: {predicted_class} Rs",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1, (0, 255, 0), 2)

        if not note_detected:
            total_amount += int(predicted_class)
            note_detected = True

            engine.say(f"{predicted_class} Rupees added")
            engine.runAndWait()

    else:
        cv2.putText(frame,
                    "No Currency Detected",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1, (0, 0, 255), 2)

        note_detected = False

    cv2.putText(frame,
                f"Total: {total_amount} Rs",
                (20, 90),
                cv2.FONT_HERSHEY_SIMPLEX,
                1, (255, 0, 0), 2)

    cv2.imshow("Currency Detection", frame)

    key = cv2.waitKey(1) & 0xFF

    if key == ord('q'):
        break

    if key == ord('r'):
        total_amount = 0

cap.release()
cv2.destroyAllWindows()
