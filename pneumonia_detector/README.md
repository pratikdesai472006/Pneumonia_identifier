# pneumonia-detector

A lightweight Python package for chest X-ray pneumonia classification. On first initialization, model weights are automatically downloaded and cached in `~/.pneumonia_detector/model.keras`.

## Installation

```bash
pip install pneumonia-detector
```

## Quickstart

```python
from pneumonia_detector import PneumoniaClassifier
classifier = PneumoniaClassifier()
result = classifier.predict("chest_xray.png")
```

## Return Format

`predict(image_path, threshold=0.5)` returns a dictionary:

```python
{"label": "Pneumonia", "confidence": 0.92}
```

Labels are `"Pneumonia"` or `"Normal"`, and `confidence` is a `float` in `[0.0, 1.0]`.
