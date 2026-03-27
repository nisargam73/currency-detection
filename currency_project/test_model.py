# import cv2
# import numpy as np
# from tensorflow.keras.models import load_model

# # Load model
# model = load_model("currency_model.h5")

# # Load image
# img = cv2.imread(r"C:\Users\91701\Desktop\currency detection\currency_project\front10.jpeg")

# if img is None:
#     print("Image not found!")
#     exit()

# # Resize for model
# img_resized = cv2.resize(img, (224,224))
# img_normalized = img_resized / 255.0
# img_reshaped = np.reshape(img_normalized, (1,224,224,3))

# # Predict
# prediction = model.predict(img_reshaped)

# classes = ['10', '20', '50', '100']
# predicted_class = classes[np.argmax(prediction)]
# confidence = np.max(prediction)

# print("Detected Currency:", predicted_class)
# print("Confidence:", confidence)

# # 🎨 Write result on original image
# text = f"Currency: {predicted_class}  ({confidence*100:.2f}%)"

# cv2.putText(
#     img,
#     text,
#     (20, 40),
#     cv2.FONT_HERSHEY_SIMPLEX,
#     1,
#     (0, 255, 0),
#     2
# )

# # Show image
# cv2.imshow("Currency Detection Result", img)
# cv2.waitKey(0)
# cv2.destroyAllWindows()
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import os

model = load_model("currency_model.keras")
class_names = ['10', '20', '50', '200', '500', 'background']

# Change this to any 200₹ test image
img_path = r"C:\Users\91701\Desktop\currency detection\currency_project\dataset\200\79.jpg"


img = image.load_img(img_path, target_size=(224, 224))
img_array = np.array(img) / 255.0
img_array = np.expand_dims(img_array, axis=0)

prediction = model.predict(img_array, verbose=0)
print("Raw predictions:", prediction)
print("Predicted class:", class_names[np.argmax(prediction)])
print("Confidence:", np.max(prediction))
