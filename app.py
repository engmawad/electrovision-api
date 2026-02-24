import os
import json
import numpy as np
from flask import Flask, request, jsonify
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.preprocessing import image
from numpy.linalg import norm

app = Flask(__name__)

# ===== Load model once =====
model = MobileNetV2(weights='imagenet', include_top=False, pooling='avg')

def image_to_vector(img_path):
    img = image.load_img(img_path, target_size=(224, 224))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = preprocess_input(img_array)
    features = model.predict(img_array, verbose=0)
    return features.flatten()

def cosine_similarity(vec1, vec2):
    vec1 = vec1 / np.linalg.norm(vec1)
    vec2 = vec2 / np.linalg.norm(vec2)
    return np.dot(vec1, vec2)

# ===== Load dataset (relative path) =====
with open("dataset_avg.json", "r") as f:
    dataset = json.load(f)

@app.route('/predict', methods=['POST'])
def predict():
    if 'image' not in request.files:
        return jsonify({"error": "No image uploaded"}), 400

    file = request.files['image']
    filepath = "temp.jpg"
    file.save(filepath)

    try:
        test_vector = image_to_vector(filepath)

        best_match = None
        best_score = -1

        for item in dataset:
            stored_vector = np.array(item["vector"])
            score = cosine_similarity(test_vector, stored_vector)

            if score > best_score:
                best_score = score
                best_match = item["name"]

        return jsonify({
            "match": best_match,
            "score": float(best_score)
        })

    finally:
        if os.path.exists(filepath):
            os.remove(filepath)

if __name__ == "__main__":
    app.run()