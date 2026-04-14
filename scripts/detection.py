from pathlib import Path

import numpy as np
import supervision as sv
from PIL import Image

from rfdetr import RFDETRMedium
from rfdetr.assets.coco_classes import COCO_CLASSES

IMAGE_PATH = Path("./VisDrone.jpg")
OUTPUT_PATH = IMAGE_PATH.with_name("output.jpg")

model = RFDETRMedium()

detections = model.predict(str(IMAGE_PATH), threshold=0.35)

labels = [f"{COCO_CLASSES[class_id]}" for class_id in detections.class_id]

base_image = np.array(Image.open(IMAGE_PATH).convert("RGB"))

try:
    source_image = detections.data["source_image"]
except (AttributeError, KeyError, TypeError):
    source_image = base_image

box_annotator = sv.BoxAnnotator()
annotated_image = box_annotator.annotate(source_image.copy(), detections)
label_annotator = sv.LabelAnnotator()
annotated_image = label_annotator.annotate(annotated_image, detections, labels)

Image.fromarray(annotated_image).save(str(OUTPUT_PATH))
