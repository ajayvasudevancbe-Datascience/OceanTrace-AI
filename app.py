"""
OceanTrace AI — Streamlit marine-trash analysis starter app.

Run:
    pip install -r requirements.txt
    streamlit run app.py

The detector is the FathomNet/MBARI marine-trash YOLO model.
A lack of detected trash is NOT proof that water is clean.
"""

import os
from pathlib import Path
from typing import Any

import streamlit as st
from PIL import Image, ImageDraw, ImageFont
import pandas as pd

st.set_page_config(
    page_title="OceanTrace AI | Marine Pollution Intelligence",
    page_icon="🌊",
    layout="wide",
)

MODEL_REPO = "FathomNet/trash-detector"
MODEL_FILE = "trash_mbari_09072023_640imgsz_50epochs_yolov8.pt"
CONFIDENCE_DEFAULT = 0.25
TRASH_LABELS = {"trash", "plastic", "debris", "waste", "litter"}

st.markdown("""
<style>
.main {background-color: #f4f8fb;}
.block-container {padding-top: 1.6rem; max-width: 1250px;}
.hero {padding: 1.2rem 1.5rem; border-radius: 16px;
       background: linear-gradient(120deg,#063b55,#087e8b); color:white;}
.small-note {color:#526575; font-size:0.88rem;}
</style>
""", unsafe_allow_html=True)

st.markdown(
    '<div class="hero"><h1>🌊 OceanTrace AI</h1>'
    '<p>Marine Pollution Detection & AI Research Assistant</p></div>',
    unsafe_allow_html=True,
)
st.write("Upload an underwater image to detect visible marine debris, inspect bounding boxes, and generate an AI-assisted observation report.")

@st.cache_resource(show_spinner="Loading marine-trash detection model...")
def load_detector():
    """Download the official FathomNet model weights once and load with Ultralytics."""
    from huggingface_hub import hf_hub_download
    from ultralytics import YOLO

    local_path = hf_hub_download(
        repo_id=MODEL_REPO,
        filename=MODEL_FILE,
    )
    return YOLO(local_path)

@st.cache_resource(show_spinner="Loading image caption and report models...")
def load_text_models():
    """Load BLIP and FLAN-T5 only when the user requests AI report generation."""
    import torch
    from transformers import BlipProcessor, BlipForConditionalGeneration
    from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

    device = "cuda" if torch.cuda.is_available() else "cpu"
    blip_name = "Salesforce/blip-image-captioning-base"
    t5_name = "google/flan-t5-base"

    blip_processor = BlipProcessor.from_pretrained(blip_name)
    blip_model = BlipForConditionalGeneration.from_pretrained(blip_name).to(device)
    t5_tokenizer = AutoTokenizer.from_pretrained(t5_name)
    t5_model = AutoModelForSeq2SeqLM.from_pretrained(t5_name).to(device)
    return device, blip_processor, blip_model, t5_tokenizer, t5_model

def draw_detections(image: Image.Image, boxes: list[dict[str, Any]]) -> Image.Image:
    output = image.convert("RGB").copy()
    draw = ImageDraw.Draw(output)
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 16)
    except OSError:
        font = ImageFont.load_default()

    for item in boxes:
        x1, y1, x2, y2 = item["xyxy"]
        label = f'{item["label"]} {item["confidence"]:.0%}'
        draw.rectangle((x1, y1, x2, y2), outline="red", width=4)
        bbox = draw.textbbox((x1, max(0, y1 - 23)), label, font=font)
        draw.rectangle(bbox, fill="red")
        draw.text((x1, max(0, y1 - 23)), label, fill="white", font=font)
    return output

def run_detection(image: Image.Image, confidence: float):
    detector = load_detector()
    result = detector.predict(source=image, conf=confidence, verbose=False)[0]
    boxes = []
    if result.boxes is not None:
        names = result.names
        for box in result.boxes:
            cls_id = int(box.cls[0].item())
            label = str(names[cls_id]).lower()
            score = float(box.conf[0].item())
            coords = [int(v) for v in box.xyxy[0].tolist()]
            boxes.append({
                "label": label,
                "confidence": score,
                "xyxy": coords,
            })
    return boxes

def make_caption(image: Image.Image, models):
    import torch
    device, processor, model, _, _ = models
    inputs = processor(images=image.convert("RGB"), return_tensors="pt").to(device)
    with torch.inference_mode():
        output = model.generate(**inputs, max_new_tokens=60)
    return processor.decode(output[0], skip_special_tokens=True)

def make_report(caption: str, boxes: list[dict[str, Any]], models):
    import torch
    device, _, _, tokenizer, model = models
    if boxes:
        detected = ", ".join(
            f'{b["label"]} ({b["confidence"]:.0%} confidence)' for b in boxes
        )
        status = "Visible debris was detected by the model."
    else:
        detected = "No target debris objects were detected above the selected confidence threshold."
        status = "No target debris was detected; this does not establish that the water is clean."

    prompt = (
        "Write a cautious, concise marine image observation report with headings "
        "Image description, Detection findings, Possible environmental relevance, "
        "and Recommended follow-up. Do not claim water quality, toxicity, or species "
        "harm from an image alone. Clearly state uncertainty. "
        f"Image caption: {caption}. Detection findings: {detected}. "
        f"Status: {status}"
    )
    tokens = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512).to(device)
    with torch.inference_mode():
        generated = model.generate(
            **tokens, max_new_tokens=220, num_beams=4, no_repeat_ngram_size=3
        )
    return tokenizer.decode(generated[0], skip_special_tokens=True)

with st.sidebar:
    st.header("⚙️ Analysis settings")
    confidence = st.slider(
        "Detection confidence threshold",
        min_value=0.05, max_value=0.90, value=CONFIDENCE_DEFAULT, step=0.05,
    )
    generate_ai_report = st.checkbox("Generate BLIP + FLAN-T5 report", value=True)
    st.divider()
    st.caption("Models are downloaded from Hugging Face on first use. First startup may take several minutes.")
    st.caption("For best results, use a machine with a GPU. CPU inference can be slow.")

left, right = st.columns([1, 1], gap="large")
with left:
    st.subheader("📤 Upload underwater image")
    uploaded = st.file_uploader(
        "Choose a JPG, JPEG or PNG image",
        type=["jpg", "jpeg", "png"],
    )
    if uploaded:
        image = Image.open(uploaded).convert("RGB")
        st.image(image, caption="Uploaded image", use_container_width=True)
        st.caption(f"Image size: {image.width} × {image.height} pixels")
    else:
        image = None
        st.info("Upload an underwater image to begin analysis.")

with right:
    st.subheader("🔎 Detection results")
    if image is not None:
        if st.button("Analyse image", type="primary", use_container_width=True):
            try:
                with st.spinner("Running marine-trash object detection..."):
                    detections = run_detection(image, confidence)
                annotated = draw_detections(image, detections)
                st.session_state["annotated"] = annotated
                st.session_state["detections"] = detections
                st.session_state["source_name"] = uploaded.name
                st.session_state.pop("caption", None)
                st.session_state.pop("report", None)
            except Exception as exc:
                st.error(
                    "Could not load or run the detector. Check your internet connection, "
                    "package installation, and model download. Technical detail: "
                    f"{exc}"
                )

    if "annotated" in st.session_state:
        st.image(
            st.session_state["annotated"],
            caption="Detection preview — red boxes indicate model detections",
            use_container_width=True,
        )
        detections = st.session_state["detections"]
        trash_hits = [d for d in detections if d["label"] in TRASH_LABELS]
        if trash_hits:
            st.error(f"Potential marine debris detected: {len(trash_hits)} detection(s).")
        elif detections:
            st.warning(
                f'{len(detections)} marine object(s) detected, but none matched the '
                "configured trash labels. Review the labels and image manually."
            )
        else:
            st.info(
                "No target objects detected above the selected threshold. "
                "This is NOT confirmation of clean water."
            )

        if detections:
            table = pd.DataFrame([
                {
                    "Detected class": d["label"],
                    "Confidence": f'{d["confidence"]:.1%}',
                    "Bounding box (x1,y1,x2,y2)": str(d["xyxy"]),
                }
                for d in detections
            ])
            st.dataframe(table, use_container_width=True, hide_index=True)

st.divider()
st.subheader("🧠 AI-generated research observation")
if "annotated" in st.session_state:
    if generate_ai_report:
        if st.button("Generate AI report", use_container_width=True):
            try:
                with st.spinner("Generating image caption and research report..."):
                    models = load_text_models()
                    caption = make_caption(image, models)
                    report = make_report(caption, st.session_state["detections"], models)
                    st.session_state["caption"] = caption
                    st.session_state["report"] = report
            except Exception as exc:
                st.error(
                    "AI report generation failed. Detection results are still available. "
                    f"Technical detail: {exc}"
                )
    else:
        st.info("Enable 'Generate BLIP + FLAN-T5 report' in the sidebar to use the language models.")

    if "caption" in st.session_state:
        st.markdown("**BLIP image caption**")
        st.write(st.session_state["caption"])
    if "report" in st.session_state:
        st.markdown("**FLAN-T5 research report**")
        st.write(st.session_state["report"])
        report_text = (
            f"OceanTrace AI — Marine Image Observation Report\n"
            f"Image: {st.session_state.get('source_name', 'uploaded image')}\n\n"
            f"Image caption: {st.session_state['caption']}\n\n"
            f"{st.session_state['report']}\n\n"
            "Caution: AI observations are preliminary. A visual model cannot establish "
            "water chemistry, toxicity, or overall water quality. Human/environmental "
            "expert verification is required."
        )
        st.download_button(
            "⬇️ Download report as TXT",
            data=report_text,
            file_name="OceanTrace_AI_Report.txt",
            mime="text/plain",
        )
else:
    st.caption("Run image detection first to enable report generation.")

st.divider()
st.markdown(
    "**Model information:** [FathomNet marine-trash detector](https://huggingface.co/FathomNet/trash-detector) · "
    "[BLIP image captioning](https://huggingface.co/Salesforce/blip-image-captioning-base) · "
    "[FLAN-T5](https://huggingface.co/google/flan-t5-base)"
)
st.markdown(
    '<p class="small-note">Research prototype only. Detection confidence is not a '
    'water-quality measurement. Model performance can vary with underwater lighting, '
    'camera type, depth, and local imagery.</p>',
    unsafe_allow_html=True,
)
