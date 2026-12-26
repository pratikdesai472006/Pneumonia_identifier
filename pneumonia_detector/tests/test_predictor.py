import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
from PIL import Image

from pneumonia_detector import PneumoniaClassifier
from pneumonia_detector.predictor import MODEL_URL


class TestPneumoniaClassifier(unittest.TestCase):
    def _create_temp_image(self, directory, size=(300, 200), mode="L"):
        image_path = Path(directory) / "sample.png"
        image = Image.new(mode, size, color=128)
        image.save(image_path)
        return image_path

    def test_predict_pneumonia_preprocessing_and_output(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            image_path = self._create_temp_image(tmpdir, size=(512, 384), mode="L")
            mock_model = MagicMock()
            mock_model.predict.return_value = np.array([[0.82]], dtype=np.float32)

            mock_tf = MagicMock()
            mock_tf.keras.models.load_model.return_value = mock_model

            fake_weights = Path(tmpdir) / "model.keras"
            fake_weights.write_bytes(b"weights")

            with patch.dict(sys.modules, {"tensorflow": mock_tf}):
                classifier = PneumoniaClassifier(weights_path=fake_weights)
                result = classifier.predict(image_path, threshold=0.5)

            mock_tf.keras.models.load_model.assert_called_once_with(str(fake_weights))
            batch = mock_model.predict.call_args.args[0]
            self.assertEqual(batch.shape, (1, 224, 224, 3))
            self.assertEqual(batch.dtype, np.float32)
            self.assertGreaterEqual(float(batch.min()), 0.0)
            self.assertLessEqual(float(batch.max()), 1.0)
            self.assertAlmostEqual(float(batch.mean()), 128.0 / 255.0, places=4)

            self.assertEqual(set(result.keys()), {"label", "confidence"})
            self.assertEqual(result["label"], "Pneumonia")
            self.assertIsInstance(result["confidence"], float)
            self.assertAlmostEqual(result["confidence"], 0.82, places=5)

    def test_predict_normal_output(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            image_path = self._create_temp_image(tmpdir, size=(224, 224), mode="RGB")
            mock_model = MagicMock()
            mock_model.predict.return_value = np.array([[0.2]], dtype=np.float32)

            mock_tf = MagicMock()
            mock_tf.keras.models.load_model.return_value = mock_model

            fake_weights = Path(tmpdir) / "model.keras"
            fake_weights.write_bytes(b"weights")

            with patch.dict(sys.modules, {"tensorflow": mock_tf}):
                classifier = PneumoniaClassifier(weights_path=fake_weights)
                result = classifier.predict(image_path, threshold=0.5)

            self.assertEqual(result["label"], "Normal")
            self.assertIsInstance(result["confidence"], float)
            self.assertAlmostEqual(result["confidence"], 0.8, places=5)

    def test_download_weights_uses_cache_dir(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            fake_home = Path(tmpdir)
            expected_path = fake_home / ".pneumonia_detector" / "model.keras"

            mock_model = MagicMock()
            mock_tf = MagicMock()
            mock_tf.keras.models.load_model.return_value = mock_model

            def fake_urlretrieve(url, target):
                Path(target).write_bytes(b"downloaded")
                return target, None

            with patch.dict(sys.modules, {"tensorflow": mock_tf}), patch(
                "pneumonia_detector.predictor.Path.home", return_value=fake_home
            ), patch(
                "pneumonia_detector.predictor.urlretrieve", side_effect=fake_urlretrieve
            ) as mock_retrieve:
                classifier = PneumoniaClassifier()

            mock_retrieve.assert_called_once_with(MODEL_URL, str(expected_path))
            mock_tf.keras.models.load_model.assert_called_once_with(str(expected_path))
            self.assertEqual(classifier.weights_path, expected_path)
            self.assertTrue(expected_path.exists())


if __name__ == "__main__":
    unittest.main()
