import streamlit as st
from PIL import Image, ImageDraw, ImageFont
from ultralytics import YOLO
from huggingface_hub import hf_hub_download
import pandas as pd
from datetime import datetime
import os

st.set_page_config(
    page_title="OceanTrace AI | Marine Pollution Intelligence",
    page_icon="🌊",
    layout="wide"
)

st.title("🌊 OceanTrace AI")
st.caption("Marine Pollution Intelligence Assistant")
st.write(
    "Upload an underwater image to inspect visible objects, review detector "
    "predictions, and generate an on-screen analysis report."
)

# -------------------- Configuration --------------------
MODEL_REPO = "FathomNet/trash-detector"
MODEL_FILE = None  # Set this to the exact .pt filename if the repo needs it.
POLLUTION_KEYWORDS = (
    "trash", "plastic", "debris", "waste", "litter", "bottle", "bag", "can"
)

@st.cache_resource(show_spinner="Loading marine debris detector...")
def load_detector():
    """Load the Hugging Face-hosted Ultralytics YOLO model."""
    if MODEL_FILE:
        weights_path = hf_hub_download(repo_id=MODEL_REPO, filename=MODEL_FILE)
        return YOLO(weights_path)

    # Ultralytics can resolve supported Hugging Face model repositories directly.
    return YOLO(f"hf://{MODEL_REPO}")

def is_pollution_label(label: str) -> bool:
    label = str(label).lower().replace("_", " ").replace("-", " ")
    return any(word in label for word in POLLUTION_KEYWORDS)

def draw_boxes(image: Image.Image, detections: list) -> Image.Image:
    """Draw red boxes using Pillow, avoiding direct OpenCV drawing calls."""
    result_image = image.copy().convert("RGB")
    draw = ImageDraw.Draw(result_image)
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 18)
    except OSError:
        font = ImageFont.load_default()

    for item in detections:
        x1, y1, x2, y2 = item["box"]
        label = f'{item["label"]} ({item["confidence"]:.0%})'
        draw.rectangle((x1, y1, x2, y2), outline="red", width=4)
        text_box = draw.textbbox((x1, max(0, y1 - 24)), label, font=font)
        draw.rectangle(text_box, fill="red")
        draw.text((x1, max(0, y1 - 24)), label, fill="white", font=font)
    return result_image

def build_report(filename: str, width: int, height: int,
                 detections: list, pollution_detections: list,
                 threshold: float) -> str:
    """Create a factual report from detector outputs; no separate text file."""
    total = len(detections)
    pollution_count = len(pollution_detections)

    if pollution_count:
        status = "Possible visible marine debris detected"
        conclusion = (
            "The detector identified one or more objects whose labels may "
            "indicate marine litter or debris. Review the highlighted image "
            "and predictions before drawing a final conclusion."
        )
    elif total:
        status = "No pollution-related label detected"
        conclusion = (
            "The detector returned objects, but none matched the app's "
            "configured pollution-related label keywords. This does not prove "
            "that the water is clean or free from pollution."
        )
    else:
        status = "No objects detected above the confidence threshold"
        conclusion = (
            "The detector did not identify objects above the selected "
            "confidence threshold. This is not proof that the water is clean; "
            "small, obscured, or unsupported objects may be missed."
        )

    lines = [
        "# OceanTrace AI – Marine Pollution Analysis Report",
        "",
        f"**Image:** {filename}",
        f"**Analysis date:** {datetime.now().strftime('%d %B %Y, %I:%M %p')}",
        f"**Image dimensions:** {width} × {height} pixels",
        f"**Confidence threshold:** {threshold:.0%}",
        "",
        "## 1. Analysis summary",
        status,
        "",
        "## 2. Detection results",
        f"- Total detected objects: {total}",
        f"- Pollution-related label matches: {pollution_count}",
    ]

    if detections:
        lines += ["", "| Detected label | Confidence | Pollution keyword match |",
                  "|---|---:|---|"]
        for item in detections:
            match = "Yes" if is_pollution_label(item["label"]) else "No"
            lines.append(
                f'| {item["label"]} | {item["confidence"]:.1%} | {match} |'
            )
    else:
        lines += ["", "No objects were returned above the selected threshold."]

    lines += [
        "",
        "## 3. Environmental interpretation",
        (
            "Visible plastic and other marine debris can pose risks to marine "
            "animals through ingestion, entanglement, and habitat damage. "
            "This image detector only analyses visual patterns; it does not "
            "measure chemical contamination, microplastics, or water quality."
        ),
        "",
        "## 4. Recommended actions",
        "- Review each highlighted detection manually.",
        "- Record the image location and capture date if known.",
        "- Arrange a field inspection before reporting a confirmed pollution incident.",
        "- Avoid disturbing wildlife or sensitive reef habitats during cleanup.",
        "- Use laboratory testing for chemical or water-quality assessment.",
        "",
        "## 5. Conclusion",
        conclusion,
        "",
        "> **Important limitation:** This is an automated visual screening report, "
        "not a verified environmental assessment. Model predictions may be "
        "incorrect or incomplete."
    ]
    return "\n".join(lines)

# -------------------- Sidebar --------------------
st.sidebar.header("⚙️ Analysis settings")
confidence = st.sidebar.slider(
    "Detection confidence threshold",
    min_value=0.10,
    max_value=0.95,
    value=0.35,
    step=0.05
)
st.sidebar.caption(
    "Only detections at or above this confidence are included. "
    "The pollution keyword list depends on the detector's class names."
)

# -------------------- Upload --------------------
uploaded_file = st.file_uploader(
    "Upload an underwater ocean image",
    type=["jpg", "jpeg", "png", "webp"]
)

if uploaded_file:
    image = Image.open(uploaded_file).convert("RGB")
    st.subheader("Uploaded image")
    st.image(image, caption=uploaded_file.name, use_container_width=True)

    if st.button("🔍 Analyse Image", type="primary", use_container_width=True):
        try:
            with st.spinner("Loading detector and analysing image..."):
                model = load_detector()
                prediction = model.predict(
                    source=image,
                    conf=confidence,
                    verbose=False
                )[0]

            names = prediction.names
            detections = []

            if prediction.boxes is not None:
                for box in prediction.boxes:
                    class_id = int(box.cls[0].item())
                    label = names.get(class_id, str(class_id)) if isinstance(names, dict) else names[class_id]
                    score = float(box.conf[0].item())
                    coords = box.xyxy[0].tolist()
                    detections.append({
                        "label": str(label),
                        "confidence": score,
                        "box": [int(round(v)) for v in coords]
                    })

            pollution_detections = [
                item for item in detections if is_pollution_label(item["label"])
            ]

            st.session_state["ocean_result"] = {
                "filename": uploaded_file.name,
                "image": image,
                "detections": detections,
                "pollution_detections": pollution_detections,
                "confidence": confidence
            }

        except Exception as exc:
            st.error(
                "Could not load or run the detector. Check the model repository, "
                "internet access, package installation, and Streamlit system "
                "dependencies."
            )
            st.code(str(exc))

# -------------------- Results and on-screen report --------------------
if "ocean_result" in st.session_state:
    result = st.session_state["ocean_result"]
    detections = result["detections"]
    pollution_detections = result["pollution_detections"]

    st.divider()
    st.header("📍 Detection results")

    col1, col2, col3 = st.columns(3)
    col1.metric("All detected objects", len(detections))
    col2.metric("Pollution-related matches", len(pollution_detections))
    col3.metric(
        "Visual screening",
        "Possible debris" if pollution_detections else "No matching label"
    )

    annotated = draw_boxes(result["image"], detections)
    st.subheader("Image with detector bounding boxes")
    st.image(annotated, caption="Red boxes show detector predictions", use_container_width=True)

    if detections:
        table = pd.DataFrame([
            {
                "Detected object": item["label"],
                "Confidence": f'{item["confidence"]:.1%}',
                "Possible pollution label": (
                    "Yes" if is_pollution_label(item["label"]) else "No"
                )
            }
            for item in detections
        ])
        st.subheader("Detection details")
        st.dataframe(table, use_container_width=True, hide_index=True)
    else:
        st.info("No objects were detected above the selected confidence threshold.")

    st.divider()
    st.header("📝 AI Analysis Report")
    st.caption("Generated from the detector's actual predictions and displayed directly here.")
    report = build_report(
        filename=result["filename"],
        width=result["image"].width,
        height=result["image"].height,
        detections=detections,
        pollution_detections=pollution_detections,
        threshold=result["confidence"]
    )
    st.markdown(report)

else:
    st.info("Upload an image and select **Analyse Image** to view detections and the report.")
