# OceanTrace AI — Streamlit Dashboard

## Features
- Upload underwater JPG/JPEG/PNG images.
- Detect marine debris using the FathomNet/MBARI YOLO object detector.
- Draw red bounding boxes around model detections.
- Display detected classes and confidence values.
- Generate an image caption with BLIP and a structured text report with FLAN-T5.
- Download the report as a TXT file.

## Setup

Use Python 3.10 or 3.11 in a virtual environment.

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
streamlit run app.py
```

The first run downloads model weights from Hugging Face. A GPU is recommended;
CPU inference may be slow.

## Models
- FathomNet/MBARI marine-trash detector:
  https://huggingface.co/FathomNet/trash-detector
- BLIP:
  https://huggingface.co/Salesforce/blip-image-captioning-base
- FLAN-T5:
  https://huggingface.co/google/flan-t5-base

## Important limitations
- The FathomNet model detects objects; it does not measure water chemistry or certify
  water as clean or polluted.
- "No target objects detected" means only that the model did not detect its target
  classes above the chosen confidence threshold.
- The model card reports expected distribution shifts from camera, lighting,
  habitat, and deployment conditions; validate it on OceanTrace AI's own test images.
- The text report is an AI-assisted draft and must be reviewed by a human.
- The current implementation uses the pretrained FathomNet detector. Your 5,130-image
  dataset is not automatically used for training. Bounding-box annotations are needed
  to fine-tune a detector for your dataset.
