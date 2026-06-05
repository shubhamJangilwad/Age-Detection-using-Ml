import cv2
from flask import Flask, render_template, request, jsonify
import base64
from tensorflow.keras.models import load_model
from PIL import Image
import io
from io import BytesIO
import numpy as np

app = Flask(__name__)

# Load the trained model
model = load_model('age_model_regression.h5')
print(model.input_shape)

# Haar cascade
def crop_face_from_image(img):
    cv_img = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    gray = cv2.cvtColor(cv_img, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5)

    if len(faces) == 0:
        print("No face detected. Using full image.")
        return img

    # Take the biggest face
    largest_face = sorted(faces, key=lambda b: b[2] * b[3], reverse=True)[0]
    x, y, w, h = largest_face
    face = cv_img[y:y+h, x:x+w]
    face = cv2.resize(face, (64, 64))
    face_rgb = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
    return Image.fromarray(face_rgb)



@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json()
        image_data = data['image'].split(',')[1]
        image_bytes = base64.b64decode(image_data)
        image = Image.open(BytesIO(image_bytes)).convert('RGB')

        # Detect and crop face using Haar
        image = crop_face_from_image(image)

        # Resize and normalize
        image = image.resize((64, 64))
        image_array = np.array(image).astype(np.float32) / 255.0
        image_array = np.expand_dims(image_array, axis=0)

        #  Predict ( model outputs normalized age [0-1])
        normalized_output = model.predict(image_array)[0][0]
        predicted_age = round(normalized_output * 100, 1)

        print(f"Raw normalized output: {normalized_output}")
        print(f"Predicted age (scaled): {predicted_age}")

        #  age category
        if predicted_age <= 10:
            age_range = "0–10"
        elif predicted_age <= 17:
            age_range = "11–17"
        elif predicted_age <= 29:
            age_range = "18–29"
        elif predicted_age <= 39:
            age_range = "30–39"
        elif predicted_age <= 49:
            age_range = "40–49"
        else:
            age_range = "50+"

        return jsonify({
            'predicted_age': float(predicted_age),
            'age_range': age_range
        })

    except Exception as e:
        print(" Error:", str(e))
        return jsonify({'error': 'Prediction failed'}), 500


if __name__ == '__main__':
    app.run(debug=True)
