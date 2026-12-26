from pathlib import Path
from urllib.request import urlretrieve

import numpy as np
from PIL import Image

MODEL_URL = "https://huggingface.co"


class PneumoniaClassifier:
    def __init__(self, weights_path=None):
        import tensorflow as tf

        if weights_path is None:
            weights_path = self._download_weights()

        self.weights_path = Path(weights_path)
        self.model = tf.keras.models.load_model(str(self.weights_path))

    def _download_weights(self):
        cache_dir = Path.home() / ".pneumonia_detector"
        cache_dir.mkdir(parents=True, exist_ok=True)
        model_path = cache_dir / "model.keras"
        if not model_path.exists():
            urlretrieve(MODEL_URL, str(model_path))
        return model_path

    def predict(self, image_path, threshold=0.5):
        with Image.open(image_path) as image:
            processed = image.convert("RGB").resize((224, 224))

        pixels = np.asarray(processed, dtype=np.float32) / 255.0
        batch = np.expand_dims(pixels, axis=0)
        prediction = self.model.predict(batch)
        score = float(np.asarray(prediction, dtype=np.float32).flat[0])

        if score >= threshold:
            return {"label": "Pneumonia", "confidence": score}
        return {"label": "Normal", "confidence": 1.0 - score}
