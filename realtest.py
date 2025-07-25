import cv2
import numpy as np
from tensorflow.keras.models import load_model

model = load_model('model/model.h5')


labels = ['apple', 'banana', 'redapple']
cap = cv2.VideoCapture(0)  # open webcam

while True:
    ret, frame = cap.read()
    if not ret:
        break

    img = cv2.resize(frame, (64, 64))  # match model input
    img_array = np.expand_dims(img / 255.0, axis=0)

    prediction = model.predict(img_array)
    predicted_class = np.argmax(prediction)
    label = labels[predicted_class]

    cv2.putText(frame, label, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.imshow("Fruit Classifier", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
