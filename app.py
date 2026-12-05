
import streamlit as st
import pandas as pd
from PIL import Image, ImageDraw
from ultralytics import YOLO
from huggingface_hub import hf_hub_download
from datetime import datetime

# =====================================================
# OCEANTRACE AI
# Marine Pollution Detection and Image Interpretation
# =====================================================

st.set_page_config(
    page_title="OceanTrace AI",
    page_icon="🌊",
    layout="wide"
)

MODEL_REPO = "FathomNet/trash-detector"
MODEL_FILE = "trash_mbari_09072023_640imgsz_50epochs_yolov8.pt"

st.title("🌊 OceanTrace AI")
st.subheader("Marine Pollution Detection and Environmental Interpretation")

st.write(
    "Upload an underwater or ocean image to detect visible marine debris "
    "and generate an environmental interpretation based on the image."
)

# =====================================================
# LOAD MODEL
# =====================================================

@st.cache_resource(show_spinner="Loading marine pollution detection model...")
def load_model():

    model_path = hf_hub_download(
        repo_id=MODEL_REPO,
        filename=MODEL_FILE,
        repo_type="model"
    )

    return YOLO(model_path)


# =====================================================
# DRAW BOUNDING BOXES
# =====================================================

def draw_boxes(image, detections):

    output = image.copy().convert("RGB")
    draw = ImageDraw.Draw(output)

    for item in detections:

        x1, y1, x2, y2 = item["box"]

        label = (
            f'{item["label"]} '
            f'{item["confidence"]:.1%}'
        )

        draw.rectangle(
            (x1, y1, x2, y2),
            outline="red",
            width=4
        )

        text_y = max(0, y1 - 22)

        draw.text(
            (x1, text_y),
            label,
            fill="red",
            stroke_width=1,
            stroke_fill="white"
        )

    return output


# =====================================================
# IMAGE-BASED INTERPRETATION REPORT
# =====================================================

def build_report(detections, image_name):

    pollution_count = len(detections)

    unique_labels = sorted({
        item["label"] for item in detections
    })

    report = []

    report.append(
        "# Interpretation Based on the Images"
    )

    report.append(f"**Image name:** {image_name}")

    report.append(
        f"**Analysis date:** "
        f"{datetime.now().strftime('%d-%m-%Y %H:%M')}"
    )

    report.append("")

    # ---------------------------------------------
    # CASE 1: POLLUTION DETECTED
    # ---------------------------------------------

    if pollution_count > 0:

        report.append("## 🔴 1. Overall Image Interpretation")

        report.append(
            "**Environmental status:** Visible Marine Pollution Detected"
        )

        report.append(
            f"**Detected pollution objects:** {pollution_count}"
        )

        report.append("")

        report.append("## 2. Detected Objects")

        for label in unique_labels:

            count = sum(
                1 for item in detections
                if item["label"] == label
            )

            report.append(f"- {label}: {count}")

        report.append("")

        report.append("## 3. Possible Pollution Reasons")

        report.append(
            "Based on the visible objects in the image:"
        )

        report.append(
            "- Improper disposal of plastic and other waste."
        )

        report.append(
            "- Waste entering marine environments through rivers "
            "and drainage systems."
        )

        report.append(
            "- Possible loss or abandonment of fishing equipment "
            "if fishing gear is visible."
        )

        report.append("")

        report.append("## 4. Possible Environmental Effects")

        report.append(
            "- Marine animals may accidentally consume plastic."
        )

        report.append(
            "- Fishing nets and ropes may cause animal entanglement."
        )

        report.append(
            "- Accumulated debris may damage coral reefs "
            "and underwater habitats."
        )

        report.append(
            "- Plastic waste may gradually break into smaller particles."
        )

        report.append("")

        report.append("## 5. Recommended Environmental Actions")

        report.append(
            "- Remove visible waste safely using suitable cleanup methods."
        )

        report.append(
            "- Reduce single-use plastic consumption."
        )

        report.append(
            "- Prevent waste from entering rivers, drains and oceans."
        )

        report.append(
            "- Conduct regular marine pollution monitoring."
        )

        report.append("")

        report.append(
            "## 6. Final Interpretation"
        )

        report.append(
            "The uploaded image contains objects identified by the "
            "marine debris detector. The photographed area shows "
            "visible signs of possible pollution. Waste management "
            "and marine cleanup measures are recommended."
        )

    # ---------------------------------------------
    # CASE 2: NO VISIBLE POLLUTION DETECTED
    # ---------------------------------------------

    else:

        report.append("## 🟢 1. Overall Image Interpretation")

        report.append(
            "**Environmental status:** No Visible Target Pollution Detected"
        )

        report.append(
            "**Detected pollution objects:** 0"
        )

        report.append("")

        report.append("## 2. Image Observations")

        report.append(
            "- No target marine debris objects were detected."
        )

        report.append(
            "- The photographed environment appears visually clear "
            "to the detector."
        )

        report.append(
            "- No visible target plastic or debris pollution was identified."
        )

        report.append("")

        report.append("## 3. Environmental Interpretation")

        report.append(
            "- The image provides a positive visual indication "
            "of the photographed area."
        )

        report.append(
            "- No visible debris-related threat was identified "
            "by the detector."
        )

        report.append(
            "- A clean-looking underwater scene supports positive "
            "visual environmental monitoring."
        )

        report.append("")

        report.append("## 4. Recommended Environmental Actions")

        report.append(
            "- Maintain clean ocean and coastal surroundings."
        )

        report.append(
            "- Avoid dumping plastic and other waste into waterways."
        )

        report.append(
            "- Continue regular marine environment monitoring."
        )

        report.append(
            "- Protect coral reefs and marine habitats."
        )

        report.append("")

        report.append(
            "## 5. Final Interpretation"
        )

        report.append(
            "The uploaded image shows no target marine debris "
            "detected by the model. The photographed environment "
            "appears visually clean. Continued monitoring and "
            "responsible waste management are recommended."
        )

    # ---------------------------------------------
    # IMPORTANT LIMITATION
    # ---------------------------------------------

    report.append("")

    report.append("## 6. Model Interpretation Limitation")

    report.append(
        "This analysis is based on visible objects detected in "
        "the uploaded image. The model cannot confirm the exact "
        "source of pollution or measure chemical contamination, "
        "bacteria, or invisible microplastics. No visible detection "
        "does not prove that water is completely clean or safe."
    )

    return "\n".join(report)


# =====================================================
# IMAGE UPLOAD
# =====================================================

uploaded_file = st.file_uploader(
    "Upload Ocean / Underwater Image",
    type=["jpg", "jpeg", "png", "webp"]
)

# =====================================================
# SETTINGS
# =====================================================

with st.sidebar:

    st.header("⚙️ Detection Settings")

    confidence = st.slider(
        "Detection Confidence",
        min_value=0.05,
        max_value=0.95,
        value=0.25,
        step=0.05
    )

    st.info(
        "Adjust the confidence threshold to control "
        "which detections are displayed."
    )


# =====================================================
# IMAGE ANALYSIS
# =====================================================

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    st.subheader("📷 Uploaded Image")

    st.image(
        image,
        caption="Original Ocean Image",
        use_container_width=True
    )

    if st.button(
        "🔍 Analyze Ocean Image",
        type="primary"
    ):

        try:

            model = load_model()

            with st.spinner(
                "Analyzing image for visible marine debris..."
            ):

                results = model.predict(
                    source=image,
                    conf=confidence,
                    verbose=False
                )

            detections = []

            if results and results[0].boxes is not None:

                result = results[0]
                names = result.names

                for box in result.boxes:

                    class_id = int(box.cls[0].item())

                    if isinstance(names, dict):
                        label = names.get(
                            class_id,
                            str(class_id)
                        )
                    else:
                        label = names[class_id]

                    score = float(box.conf[0].item())

                    coordinates = [
                        int(value)
                        for value in box.xyxy[0].tolist()
                    ]

                    detections.append({
                        "label": str(label),
                        "confidence": score,
                        "box": coordinates
                    })

            st.session_state["ocean_result"] = {
                "image": image,
                "detections": detections,
                "image_name": uploaded_file.name
            }

            st.success("Image analysis completed!")

        except Exception as error:

            st.error(
                "Unable to load or run the pollution detection model."
            )

            st.exception(error)


# =====================================================
# DISPLAY RESULTS AND REPORT
# =====================================================

if "ocean_result" in st.session_state:

    result_data = st.session_state["ocean_result"]

    detections = result_data["detections"]

    st.divider()

    st.header("📊 Image Analysis Results")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Detected Objects",
        len(detections)
    )

    col2.metric(
        "Pollution Status",
        "Detected" if detections else "Not Detected"
    )

    col3.metric(
        "Image",
        "Analyzed"
    )

    # Display detection image

    st.subheader("🎯 Detection Visualization")

    if detections:

        result_image = draw_boxes(
            result_data["image"],
            detections
        )

        st.image(
            result_image,
            caption="Red boxes indicate detected objects",
            use_container_width=True
        )

        st.subheader("Detected Object Details")

        table = pd.DataFrame([
            {
                "Object": item["label"],
                "Confidence": f'{item["confidence"]:.2%}',
                "Bounding Box": str(item["box"])
            }
            for item in detections
        ])

        st.dataframe(
            table,
            use_container_width=True
        )

    else:

        st.success(
            "No objects were detected above the selected confidence threshold."
        )

        st.image(
            result_data["image"],
            caption="No target objects detected",
            use_container_width=True
        )

    # Generate report

    st.divider()

    report = build_report(
        detections,
        result_data["image_name"]
    )

    st.markdown(report)

else:

    st.info(
        "Upload an ocean image and click Analyze Ocean Image "
        "to generate the interpretation report."
    )

