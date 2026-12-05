
import streamlit as st
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
from ultralytics import YOLO
from huggingface_hub import hf_hub_download
from collections import Counter
from datetime import datetime

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="OceanTrace AI",
    page_icon="🌊",
    layout="wide"
)

MODEL_REPO = "FathomNet/trash-detector"
MODEL_FILE = "trash_mbari_09072023_640imgsz_50epochs_yolov8.pt"

# --------------------------------------------------
# LOAD MODEL
# --------------------------------------------------

@st.cache_resource
def load_model():
    model_path = hf_hub_download(
        repo_id=MODEL_REPO,
        filename=MODEL_FILE,
        repo_type="model"
    )
    return YOLO(model_path)


# --------------------------------------------------
# DETECTION CATEGORY INFORMATION
# --------------------------------------------------

CATEGORY_INFO = {
    "plastic": {
        "category": "Plastic waste",
        "possible_source": "Possible improper disposal of plastic materials or waste entering the ocean.",
        "risk": "Marine animals may mistake plastic for food. Plastic waste can also remain in the environment for a long time.",
        "action": "Remove visible plastic safely, improve waste collection, and reduce single-use plastic."
    },
    "bottle": {
        "category": "Plastic or glass container",
        "possible_source": "Possible discarded beverage or household containers.",
        "risk": "Containers can contribute to marine litter and may create ingestion or entanglement hazards.",
        "action": "Collect and dispose of containers responsibly. Improve recycling and coastal waste collection."
    },
    "bag": {
        "category": "Plastic bag",
        "possible_source": "Possible plastic bag disposal or waste transported from coastal areas.",
        "risk": "Plastic bags can be mistaken for food by marine animals and may cause entanglement.",
        "action": "Remove the bag safely and reduce plastic bag usage."
    },
    "net": {
        "category": "Fishing net",
        "possible_source": "Possible abandoned, lost, or discarded fishing equipment.",
        "risk": "Lost fishing nets can trap marine animals and damage underwater habitats.",
        "action": "Arrange safe removal by trained personnel and encourage responsible fishing gear management."
    },
    "fishing": {
        "category": "Fishing equipment",
        "possible_source": "Possible fishing-related waste or lost fishing equipment.",
        "risk": "Fishing equipment may cause entanglement and physical damage to marine life.",
        "action": "Inspect and safely remove the equipment. Promote responsible fishing practices."
    },
    "rope": {
        "category": "Rope or cord",
        "possible_source": "Possible discarded rope or marine equipment.",
        "risk": "Rope can entangle fish, turtles, and other marine organisms.",
        "action": "Arrange safe removal and prevent ropes from being discarded into the sea."
    },
    "can": {
        "category": "Metal container",
        "possible_source": "Possible discarded beverage or food containers.",
        "risk": "Discarded containers can contribute to marine litter and may damage habitats.",
        "action": "Collect and recycle containers using appropriate waste-management facilities."
    },
    "cup": {
        "category": "Disposable cup",
        "possible_source": "Possible discarded food-service or beverage packaging.",
        "risk": "Disposable items can contribute to marine debris and may be encountered by marine animals.",
        "action": "Collect the item and encourage reusable alternatives."
    },
    "metal": {
        "category": "Metal waste",
        "possible_source": "Possible discarded metal objects or equipment.",
        "risk": "Metal debris can damage habitats and may create hazards for marine organisms.",
        "action": "Arrange safe collection and appropriate recycling or disposal."
    },
    "cloth": {
        "category": "Fabric waste",
        "possible_source": "Possible discarded fabric or textile material.",
        "risk": "Fabric debris can become part of marine litter and may interact with marine organisms.",
        "action": "Remove the material safely and prevent textile waste from entering waterways."
    },
    "rubber": {
        "category": "Rubber waste",
        "possible_source": "Possible discarded rubber products or equipment.",
        "risk": "Rubber debris can persist in the environment and contribute to marine litter.",
        "action": "Collect and dispose of the material through appropriate waste-management facilities."
    }
}


# --------------------------------------------------
# IDENTIFY POLLUTION CATEGORY FROM MODEL LABEL
# --------------------------------------------------

def get_category_info(label):

    label = label.lower().replace("_", " ").replace("-", " ")

    for keyword, information in CATEGORY_INFO.items():
        if keyword in label:
            return information

    return {
        "category": label.title(),
        "possible_source": "The detector identified this object, but its specific pollution source is not confirmed.",
        "risk": "The detected object may contribute to marine debris. Its actual environmental impact requires further inspection.",
        "action": "Inspect the object and arrange safe removal if it is confirmed to be waste."
    }


# --------------------------------------------------
# DRAW DETECTION BOXES
# --------------------------------------------------

def draw_boxes(image, detections):

    output = image.copy()
    draw = ImageDraw.Draw(output)

    try:
        font = ImageFont.truetype("arial.ttf", 18)
    except:
        font = ImageFont.load_default()

    for detection in detections:

        x1, y1, x2, y2 = detection["box"]

        label = detection["label"]
        confidence = detection["confidence"]

        draw.rectangle(
            [x1, y1, x2, y2],
            outline="red",
            width=4
        )

        text = f"{label} {confidence:.2f}"

        draw.text(
            (x1, max(0, y1 - 22)),
            text,
            fill="red",
            font=font
        )

    return output


# --------------------------------------------------
# GENERATE IMAGE-DEPENDENT REPORT
# --------------------------------------------------

def build_report(detections, image_name, image_size):

    width, height = image_size
    total_image_area = width * height

    report = []

    report.append("# 🌊 OceanTrace AI - Image Analysis Report")
    report.append(f"**Image:** {image_name}")
    report.append(f"**Analysis date:** {datetime.now().strftime('%d-%m-%Y %H:%M:%S')}")
    report.append("---")

    # No target objects detected
    if len(detections) == 0:

        report.append("## 🔍 Detection Result")
        report.append(
            "No target pollution objects were detected above the selected confidence threshold."
        )

        report.append("## 🌱 Environmental Interpretation")
        report.append(
            "The uploaded image appears visually clear to the detector with respect to "
            "the object categories it can recognize."
        )

        report.append("## ✅ Recommended Actions")
        report.append(
            "- Continue regular underwater monitoring."
        )
        report.append(
            "- Prevent waste from entering rivers and coastal areas."
        )
        report.append(
            "- Maintain responsible waste disposal and recycling practices."
        )

        report.append("## ⚠️ Important Limitation")
        report.append(
            "No detection does not prove that the water is chemically clean or safe. "
            "The model cannot confirm invisible microplastics, dissolved pollutants, "
            "bacteria, or water quality."
        )

        return "\n\n".join(report)

    # Calculate actual detection statistics
    labels = [item["label"] for item in detections]
    counts = Counter(labels)

    average_confidence = sum(
        item["confidence"] for item in detections
    ) / len(detections)

    total_box_area = 0

    for item in detections:

        x1, y1, x2, y2 = item["box"]

        box_area = max(0, x2 - x1) * max(0, y2 - y1)

        total_box_area += box_area

    coverage = min(
        100,
        (total_box_area / total_image_area) * 100
    )

    # Detection summary
    report.append("## 🔍 Detection Summary")
    report.append(f"- **Detected objects:** {len(detections)}")
    report.append(f"- **Unique object types:** {len(counts)}")
    report.append(f"- **Average confidence:** {average_confidence:.2%}")
    report.append(f"- **Approximate detected image coverage:** {coverage:.2f}%")

    report.append("### Detected Object Counts")

    for label, count in counts.most_common():

        report.append(f"- **{label.title()}:** {count}")

    # Dominant detected object
    dominant_label, dominant_count = counts.most_common(1)[0]

    report.append("---")
    report.append("## 🧠 Image-Specific Environmental Interpretation")

    report.append(
        f"The most frequently detected object in this image is "
        f"**{dominant_label.title()}**, with {dominant_count} detection(s)."
    )

    # Build report for each actual detected class
    report.append("## 📋 Category-wise Analysis")

    for label, count in counts.most_common():

        information = get_category_info(label)

        report.append(f"### {information['category']}")

        report.append(f"- **Detected quantity:** {count}")

        report.append(
            f"- **Possible source:** {information['possible_source']}"
        )

        report.append(
            f"- **Potential environmental risk:** {information['risk']}"
        )

        report.append(
            f"- **Recommended action:** {information['action']}"
        )

    # Image-based detection level
    report.append("---")
    report.append("## 📊 Detection Observation")

    if len(detections) >= 10 or coverage >= 15:

        report.append(
            "**Higher detected-object presence:** This image contains a relatively "
            "large number of detections or a larger detected image area. "
            "Further inspection and cleanup assessment may be useful."
        )

    elif len(detections) >= 4 or coverage >= 5:

        report.append(
            "**Moderate detected-object presence:** Several objects or a noticeable "
            "detected area were identified. Review the image and assess safe removal."
        )

    else:

        report.append(
            "**Lower detected-object presence:** A small number of target objects "
            "were identified. Individual inspection and monitoring are recommended."
        )

    report.append("---")
    report.append("## ⚠️ Important Limitation")

    report.append(
        "This report is generated from the object labels, counts, confidence scores, "
        "and bounding boxes detected by the model in this image. Possible sources and "
        "risks are general interpretations, not confirmed causes."
    )

    report.append(
        "The model cannot determine chemical water quality, identify invisible "
        "microplastics, or prove that an area is environmentally safe."
    )

    return "\n\n".join(report)


# --------------------------------------------------
# MAIN APPLICATION
# --------------------------------------------------

st.title("🌊 OceanTrace AI")
st.subheader("Marine Pollution Detection and Intelligence Assistant")

st.write(
    "Upload an underwater image to detect visible marine debris, "
    "visualize detected objects, and generate an image-dependent report."
)

st.divider()

# Sidebar
st.sidebar.title("⚙️ Detection Settings")

confidence_threshold = st.sidebar.slider(
    "Confidence Threshold",
    min_value=0.10,
    max_value=0.90,
    value=0.35,
    step=0.05
)

st.sidebar.info(
    "Higher confidence values reduce low-confidence detections."
)

# Upload image
uploaded_file = st.file_uploader(
    "Upload an underwater image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    st.subheader("📷 Uploaded Image")

    st.image(
        image,
        caption="Original Underwater Image",
        use_container_width=True
    )

    if st.button("🔍 Analyze Image", type="primary"):

        try:

            with st.spinner("Loading AI model and analyzing image..."):

                model = load_model()

                results = model.predict(
                    source=image,
                    conf=confidence_threshold,
                    verbose=False
                )

                result = results[0]

                detections = []

                # Extract actual model detections
                if result.boxes is not None:

                    for box in result.boxes:

                        class_id = int(box.cls[0].item())

                        confidence = float(box.conf[0].item())

                        label = result.names[class_id]

                        coordinates = box.xyxy[0].tolist()

                        detections.append({
                            "label": str(label),
                            "confidence": confidence,
                            "box": coordinates
                        })

                # Draw boxes
                annotated_image = draw_boxes(
                    image,
                    detections
                )

                # Generate report from this image's detections
                report = build_report(
                    detections,
                    uploaded_file.name,
                    image.size
                )

                # Save results in session state
                st.session_state["oceantrace_image"] = annotated_image
                st.session_state["oceantrace_detections"] = detections
                st.session_state["oceantrace_report"] = report
                st.session_state["oceantrace_name"] = uploaded_file.name

        except Exception as error:

            st.error("Could not analyze the image.")

            st.exception(error)


# --------------------------------------------------
# DISPLAY RESULTS
# --------------------------------------------------

if "oceantrace_report" in st.session_state:

    detections = st.session_state["oceantrace_detections"]

    st.divider()

    st.header("📊 Image Analysis Results")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Detected Objects",
        len(detections)
    )

    col2.metric(
        "Unique Classes",
        len(set(item["label"] for item in detections))
    )

    if detections:

        average_confidence = sum(
            item["confidence"] for item in detections
        ) / len(detections)

        col3.metric(
            "Average Confidence",
            f"{average_confidence:.2%}"
        )

    else:

        col3.metric(
            "Average Confidence",
            "N/A"
        )

    # Annotated image
    st.subheader("🎯 Detected Pollution Objects")

    st.image(
        st.session_state["oceantrace_image"],
        caption="Red boxes indicate model detections",
        use_container_width=True
    )

    # Detection table
    if detections:

        st.subheader("📋 Detection Details")

        detection_table = pd.DataFrame([
            {
                "Object": item["label"],
                "Confidence": round(item["confidence"], 4)
            }
            for item in detections
        ])

        st.dataframe(
            detection_table,
            use_container_width=True,
            hide_index=True
        )

    # Dynamic report
    st.divider()

    st.header("📝 Automatically Generated Report")

    st.markdown(
        st.session_state["oceantrace_report"]
    )

    st.divider()

    st.caption(
        "OceanTrace AI | AI-assisted visual marine debris analysis"
    )

 

   

     



