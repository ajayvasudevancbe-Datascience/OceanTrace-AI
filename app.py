import streamlit as st
from PIL import Image, ImageDraw, ImageFont
from ultralytics import YOLO
from huggingface_hub import hf_hub_download
import pandas as pd
from datetime import datetime
import os

# ---------------------------------------------------------
# OceanTrace AI - Marine Pollution Detection
# ---------------------------------------------------------
st.set_page_config(
    page_title="OceanTrace AI",
    page_icon="🌊",
    layout="wide"
)

MODEL_REPO = "FathomNet/trash-detector"
MODEL_FILE = "trash_mbari_09072023_640imgsz_50epochs_yolov8.pt"

POLLUTION_KEYWORDS = (
    "trash", "plastic", "debris", "waste", "litter",
    "bottle", "bag", "can", "fishing", "net"
)


@st.cache_resource(show_spinner="Loading the marine debris detection model...")
def load_detector():
    """Download model weights from Hugging Face and load YOLO."""
    weights_path = hf_hub_download(
        repo_id=MODEL_REPO,
        filename=MODEL_FILE,
        repo_type="model"
    )
    return YOLO(weights_path)


def is_pollution_label(label):
    label = str(label).lower()
    return any(word in label for word in POLLUTION_KEYWORDS)


def draw_detections(image, detections):
    """Draw red boxes and labels on a copy of the uploaded image."""
    result_image = image.copy().convert("RGB")
    draw = ImageDraw.Draw(result_image)

    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 18)
    except OSError:
        font = ImageFont.load_default()

    for item in detections:
        x1, y1, x2, y2 = item["box"]
        label_text = f'{item["label"]} {item["confidence"]:.2f}'
        draw.rectangle((x1, y1, x2, y2), outline="red", width=4)

        # Place the label just above the box where possible.
        text_y = max(0, y1 - 24)
        draw.text((x1 + 2, text_y), label_text, fill="red", font=font)

    return result_image


def create_report(filename, image_size, detections, threshold):
    total = len(detections)
    lines = [
        "# OceanTrace AI – Marine Image Analysis Report",
        "",
        f"**Image:** {filename}",
        f"**Analysis date:** {datetime.now().strftime('%d %B %Y, %I:%M %p')}",
        f"**Image dimensions:** {image_size[0]} × {image_size[1]} pixels",
        f"**Confidence threshold:** {threshold:.2f}",
        "",
        "## Detection summary",
        f"- Potential marine-debris detections: **{total}**",
    ]

    if total:
        counts = {}
        for item in detections:
            counts[item["label"]] = counts.get(item["label"], 0) + 1
        lines.append("- Detected classes: " + ", ".join(
            f"{name} ({count})" for name, count in sorted(counts.items())
        ))
        lines.extend([
            "",
            "## Detection details",
            "| Class | Confidence |",
            "|---|---:|"
        ])
        for item in detections:
            lines.append(f'| {item["label"]} | {item["confidence"]:.1%} |')
        status = "Potential debris detected"
    else:
        lines.append("- No matching marine-debris objects were detected above the selected confidence threshold.")
        status = "No matching debris detected"

    lines.extend([
        "",
        "## Interpretation",
        f"**Result:** {status}.",
        "",
        "This result is an automated visual screening, not proof that the water is clean or polluted. "
        "The model may miss objects or produce false detections. It does not test chemical, biological, "
        "or microplastic contamination.",
        "",
        "## Suggested next step",
        "Review the highlighted image and verify detections manually before using this result for research or reporting."
    ])
    return "\n".join(lines)


st.title("🌊 OceanTrace AI")
st.subheader("Marine Pollution Intelligence Assistant")
st.write(
    "Upload an underwater or ocean image to screen it for visible marine debris. "
    "Detected objects are highlighted with red bounding boxes."
)

with st.sidebar:
    st.header("Detection settings")
    confidence_threshold = st.slider(
        "Confidence threshold",
        min_value=0.10,
        max_value=0.95,
        value=0.25,
        step=0.05
    )
    st.caption("Increase the threshold to show only more confident detections.")

uploaded_file = st.file_uploader(
    "Upload an ocean image",
    type=["jpg", "jpeg", "png", "webp"]
)

if uploaded_file is not None:
    try:
        original_image = Image.open(uploaded_file).convert("RGB")
    except Exception as exc:
        st.error(f"Could not open this image: {exc}")
        st.stop()

    left, right = st.columns(2)
    with left:
        st.markdown("### Uploaded image")
        st.image(original_image, use_container_width=True)

    if st.button("Analyze image", type="primary"):
        try:
            detector = load_detector()
            with st.spinner("Analyzing image for visible marine debris..."):
                prediction_results = detector.predict(
                    source=original_image,
                    conf=confidence_threshold,
                    verbose=False
                )

            detections = []
            if prediction_results:
                result = prediction_results[0]
                names = result.names

                if result.boxes is not None:
                    for box in result.boxes:
                        class_id = int(box.cls[0].item())
                        confidence = float(box.conf[0].item())
                        label = names.get(class_id, str(class_id))

                        # Keep only labels that appear related to marine debris.
                        if is_pollution_label(label):
                            coords = box.xyxy[0].tolist()
                            detections.append({
                                "label": str(label),
                                "confidence": confidence,
                                "box": [int(round(value)) for value in coords]
                            })

            annotated_image = draw_detections(original_image, detections)
            report = create_report(
                uploaded_file.name,
                original_image.size,
                detections,
                confidence_threshold
            )

            st.session_state["oceantrace_result"] = {
                "annotated_image": annotated_image,
                "detections": detections,
                "report": report
            }

        except Exception as exc:
            st.error(
                "The detector could not be loaded or the image could not be analyzed. "
                "Check the model repository, model filename, internet access, and installed packages."
            )
            st.exception(exc)

    result_data = st.session_state.get("oceantrace_result")
    if result_data is not None:
        with right:
            st.markdown("### Detection result")
            st.image(result_data["annotated_image"], use_container_width=True)

        st.markdown("## Analysis results")
        detection_rows = [
            {
                "Detected object": item["label"],
                "Confidence": f'{item["confidence"]:.1%}',
                "Bounding box (x1, y1, x2, y2)": str(tuple(item["box"]))
            }
            for item in result_data["detections"]
        ]

        if detection_rows:
            st.dataframe(pd.DataFrame(detection_rows), use_container_width=True)
            st.success(f'{len(detection_rows)} potential debris object(s) detected.')
        else:
            st.info("No matching marine-debris objects were detected at this confidence threshold.")

        st.markdown("## Generated report")
        st.markdown(result_data["report"])

else:
    st.info("Upload an image to begin the analysis.")

st.markdown("---")
st.caption(
    "OceanTrace AI is a visual screening prototype. Results require human review "
    "and do not establish environmental or chemical water quality."
)
