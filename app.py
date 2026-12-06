
import streamlit as st
import torch
import cv2
import numpy as np
import pandas as pd
import textwrap

from PIL import Image
from transformers import (
    CLIPProcessor,
    CLIPModel,
    BlipProcessor,
    BlipForConditionalGeneration
)


# =====================================================
# PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="Ocean Trace | Water Intelligence",
    page_icon="🌊",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =====================================================
# OCEAN TRACE THEME
# =====================================================

st.markdown("""
<style>

.stApp {
    background:
        radial-gradient(circle at top right, #312E81 0%, transparent 35%),
        linear-gradient(135deg, #06142E, #0B2454, #241044);
    color: #FFFFFF;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
    max-width: 1450px;
}

h1 {
    color: #C4B5FD !important;
    font-weight: 800 !important;
}

h2 {
    color: #93C5FD !important;
}

h3 {
    color: #A78BFA !important;
}

p, label, span {
    color: #E0E7FF;
}

/* Sidebar */

[data-testid="stSidebar"] {
    background: linear-gradient(
        180deg,
        #06142E,
        #102B60,
        #30105E
    );
    border-right: 1px solid #4F46E5;
}

/* Buttons */

.stButton > button,
.stDownloadButton > button {
    background: linear-gradient(
        90deg,
        #075985,
        #1D4ED8,
        #6D28D9
    );
    color: white;
    border: 1px solid #818CF8;
    border-radius: 12px;
    font-weight: 700;
    padding: 10px 20px;
}

.stButton > button:hover,
.stDownloadButton > button:hover {
    background: linear-gradient(
        90deg,
        #6D28D9,
        #2563EB
    );
    color: white;
    border: 1px solid #C4B5FD;
}

/* Metrics */

[data-testid="stMetric"] {
    background: rgba(30, 64, 175, 0.25);
    border: 1px solid #6366F1;
    border-radius: 15px;
    padding: 16px;
}

[data-testid="stMetricValue"] {
    color: #FFFFFF;
}

/* Image uploader */

[data-testid="stFileUploader"] {
    background: rgba(37, 99, 235, 0.12);
    border: 1px dashed #A78BFA;
    border-radius: 15px;
    padding: 18px;
}

/* Tables */

[data-testid="stDataFrame"] {
    border: 1px solid #6366F1;
    border-radius: 12px;
}

/* Cards */

.ocean-card {
    background: linear-gradient(
        135deg,
        rgba(30, 64, 175, 0.35),
        rgba(109, 40, 217, 0.30)
    );
    border: 1px solid #6366F1;
    border-radius: 16px;
    padding: 22px;
    margin-bottom: 15px;
}

/* Header */

.ocean-header {
    background: linear-gradient(
        110deg,
        #082F65,
        #1D4ED8,
        #6D28D9
    );
    border: 1px solid #818CF8;
    border-radius: 20px;
    padding: 30px;
    margin-bottom: 25px;
}

/* Interpretation */

.ocean-status {
    background: rgba(109, 40, 217, 0.22);
    border-left: 5px solid #A78BFA;
    padding: 16px;
    border-radius: 10px;
    margin-top: 12px;
}

/* Divider */

hr {
    border-color: #4F46E5;
}

</style>
""", unsafe_allow_html=True)


# =====================================================
# MODEL CONFIGURATION
# =====================================================

CLIP_MODEL_NAME = "openai/clip-vit-base-patch32"

BLIP_MODEL_NAME = "Salesforce/blip-image-captioning-base"


# =====================================================
# LOAD CLIP MODEL
# =====================================================

@st.cache_resource(show_spinner="Loading CLIP model...")
def load_clip_model():

    processor = CLIPProcessor.from_pretrained(
        CLIP_MODEL_NAME
    )

    model = CLIPModel.from_pretrained(
        CLIP_MODEL_NAME
    )

    model.eval()

    return processor, model


# =====================================================
# LOAD BLIP MODEL
# =====================================================

@st.cache_resource(show_spinner="Loading BLIP model...")
def load_blip_model():

    processor = BlipProcessor.from_pretrained(
        BLIP_MODEL_NAME
    )

    model = BlipForConditionalGeneration.from_pretrained(
        BLIP_MODEL_NAME
    )

    model.eval()

    return processor, model


# =====================================================
# IMAGE PROPERTIES
# =====================================================

def get_image_properties(image):

    image_array = np.array(
        image.convert("RGB")
    )

    image_bgr = cv2.cvtColor(
        image_array,
        cv2.COLOR_RGB2BGR
    )

    hsv = cv2.cvtColor(
        image_bgr,
        cv2.COLOR_BGR2HSV
    )

    gray = cv2.cvtColor(
        image_bgr,
        cv2.COLOR_BGR2GRAY
    )

    brightness = float(np.mean(gray))

    contrast = float(np.std(gray))

    saturation = float(np.mean(hsv[:, :, 1]))

    sharpness = float(
        cv2.Laplacian(
            gray,
            cv2.CV_64F
        ).var()
    )

    rgb = np.mean(
        image_array,
        axis=(0, 1)
    )

    return {
        "Brightness": round(brightness, 2),
        "Contrast": round(contrast, 2),
        "Saturation": round(saturation, 2),
        "Sharpness": round(sharpness, 2),
        "Average Red": round(float(rgb[0]), 2),
        "Average Green": round(float(rgb[1]), 2),
        "Average Blue": round(float(rgb[2]), 2)
    }


# =====================================================
# CLIP WATER IMAGE CLASSIFICATION
# =====================================================

def analyze_water_image(image):

    processor, model = load_clip_model()

    labels = [
        "clear clean water",
        "polluted water",
        "muddy water",
        "dirty water",
        "oily water",
        "water with plastic waste",
        "water with garbage",
        "water with algae",
        "cloudy water",
        "a clean river or lake"
    ]

    inputs = processor(
        text=labels,
        images=image,
        return_tensors="pt",
        padding=True
    )

    with torch.no_grad():

        outputs = model(**inputs)

        probabilities = outputs.logits_per_image.softmax(
            dim=1
        )[0]

    scores = probabilities.cpu().numpy()

    results = pd.DataFrame({
        "Category": labels,
        "Similarity (%)": np.round(scores * 100, 2)
    })

    results = results.sort_values(
        by="Similarity (%)",
        ascending=False
    ).reset_index(drop=True)

    pollution_labels = [
        "polluted water",
        "muddy water",
        "dirty water",
        "oily water",
        "water with plastic waste",
        "water with garbage",
        "water with algae",
        "cloudy water"
    ]

    pollution_score = sum(
        float(scores[labels.index(label)])
        for label in pollution_labels
    ) * 100

    top_index = int(np.argmax(scores))

    top_category = labels[top_index]

    top_score = float(scores[top_index] * 100)

    return (
        results,
        top_category,
        top_score,
        pollution_score
    )


# =====================================================
# BLIP IMAGE DESCRIPTION
# =====================================================

def generate_image_description(image):

    processor, model = load_blip_model()

    inputs = processor(
        images=image,
        return_tensors="pt"
    )

    with torch.no_grad():

        output = model.generate(
            **inputs,
            max_new_tokens=60
        )

    description = processor.decode(
        output[0],
        skip_special_tokens=True
    )

    return description


# =====================================================
# DYNAMIC IMAGE INTERPRETATION
# =====================================================

def get_interpretation(category):

    interpretations = {

        "clear clean water":
            "The strongest AI visual match is clear-looking water. "
            "Visual appearance alone cannot establish water safety.",

        "a clean river or lake":
            "The strongest AI visual match is a clean river or lake. "
            "Laboratory testing is needed to confirm water quality.",

        "polluted water":
            "The image has a stronger visual match with a polluted-water "
            "category. Further environmental inspection is recommended.",

        "muddy water":
            "The image has a stronger visual match with muddy water. "
            "Natural soil and sediment may also cause this appearance.",

        "dirty water":
            "The image has a stronger visual match with dirty-looking "
            "water. Actual contamination is not confirmed.",

        "oily water":
            "The image has a stronger visual match with oily-looking "
            "water. Oil contamination needs physical testing.",

        "water with plastic waste":
            "The image has a stronger visual match with water containing "
            "plastic-like waste. Inspect visible objects carefully.",

        "water with garbage":
            "The image has a stronger visual match with water containing "
            "garbage-like material.",

        "water with algae":
            "The image has a stronger visual match with algae-like "
            "water. Algae can also occur naturally.",

        "cloudy water":
            "The image has a stronger visual match with cloudy water. "
            "Cloudiness can have natural or pollution-related causes."
    }

    return interpretations.get(
        category,
        "The AI model identified a visual category. "
        "Additional inspection is recommended."
    )


# =====================================================
# REPORT GENERATION
# =====================================================

def generate_report(
    filename,
    description,
    category,
    similarity,
    pollution_score,
    properties
):

    interpretation = get_interpretation(category)

    report = f"""
# OCEAN TRACE
## Water Pollution Image Analysis Report

### Image Information

- Image: {filename}
- Analysis: AI-based visual image analysis

### AI Image Description

{description}

### AI Classification

- Strongest Matching Category: {category}
- Top Category Similarity: {similarity:.2f}%
- Combined Pollution-Category Similarity: {pollution_score:.2f}%

### Environmental Interpretation

{interpretation}

### Image Properties

| Property | Value |
|---|---:|
| Brightness | {properties["Brightness"]} |
| Contrast | {properties["Contrast"]} |
| Saturation | {properties["Saturation"]} |
| Sharpness | {properties["Sharpness"]} |
| Average Red | {properties["Average Red"]} |
| Average Green | {properties["Average Green"]} |
| Average Blue | {properties["Average Blue"]} |

### Scientific Limitations

This application performs visual image analysis only.

CLIP similarity values are relative comparisons among selected
text categories. They are not calibrated pollution probabilities.

This application cannot measure:

- pH
- Turbidity
- Dissolved oxygen
- Heavy metals
- Bacteria
- Chemical contamination
- COD or BOD
- Oil concentration

Clear-looking water is not necessarily safe to drink.

Laboratory testing is required to confirm actual water quality.

---
Generated by Ocean Trace
AI-Powered Water Pollution Image Analysis
"""

    return report


# =====================================================
# SIDEBAR
# =====================================================

with st.sidebar:

    st.markdown(
        textwrap.dedent("""
        <h1 style="color:#A78BFA !important;">
            🌊 OCEAN TRACE
        </h1>
        <p>Environmental Intelligence Dashboard</p>
        """),
        unsafe_allow_html=True
    )

    st.divider()

    st.markdown("### 📌 Dashboard Sections")

    st.write("🖼️ Image Upload")

    st.write("🤖 AI Image Analysis")

    st.write("📊 Image Properties")

    st.write("🌍 Environmental Interpretation")

    st.write("📄 Analysis Report")

    st.divider()

    st.markdown("### About Ocean Trace")

    st.write(
        "Ocean Trace uses AI image models to compare "
        "water images with different visual water categories."
    )

    st.divider()

    st.caption(
        "Built with Python | Streamlit | CLIP | BLIP | OpenCV"
    )


# =====================================================
# MAIN HEADER
# =====================================================

st.markdown("""
<div class="ocean-header">
    <div style="text-align:center;">

        <p style="
            color:#7DD3FC;
            font-size:14px;
            font-weight:700;
            letter-spacing:4px;
            margin-bottom:12px;">
            ENVIRONMENTAL INTELLIGENCE PLATFORM
        </p>

        <h1 style="
            color:#FFFFFF !important;
            font-size:48px;
            font-weight:900;
            letter-spacing:3px;
            margin-bottom:10px;">
            🌊 OCEAN TRACE
        </h1>

        <h2 style="
            color:#BFDBFE !important;
            font-size:25px;
            font-weight:600;
            margin-bottom:18px;">
            AI-Powered Water Quality Visual Analysis
        </h2>

        <p style="
            color:#E0F2FE;
            font-size:16px;
            line-height:1.8;
            max-width:750px;
            margin:auto;">
            Discover water conditions through artificial intelligence.
            Upload an image to explore visual classification,
            image insights and environmental interpretation.
        </p>

        <div style="
            margin-top:25px;
            display:flex;
            justify-content:center;
            gap:12px;
            flex-wrap:wrap;">

            <span style="
                background:#0C4A6E;
                color:#BAE6FD;
                padding:9px 18px;
                border-radius:25px;">
                🤖 AI Analysis
            </span>

            <span style="
                background:#1E3A8A;
                color:#DBEAFE;
                padding:9px 18px;
                border-radius:25px;">
                📊 Image Insights
            </span>

            <span style="
                background:#4C1D95;
                color:#E9D5FF;
                padding:9px 18px;
                border-radius:25px;">
                🌍 Environment
            </span>

        </div>
    </div>
</div>
""", unsafe_allow_html=True)


# =====================================================
# DASHBOARD INTRODUCTION
# =====================================================

st.markdown("## Welcome to Ocean Trace")

st.write(
    "Upload a water image to explore AI-based visual "
    "classification, image properties and environmental interpretation."
)


# =====================================================
# IMAGE UPLOAD
# =====================================================

st.markdown("## 🖼️ Upload Water Image")

uploaded_file = st.file_uploader(
    "Choose a JPG, JPEG or PNG image",
    type=["jpg", "jpeg", "png"]
)


# =====================================================
# IMAGE ANALYSIS
# =====================================================

if uploaded_file is not None:

    try:

        image = Image.open(
            uploaded_file
        ).convert("RGB")

        st.divider()

        st.markdown("## Uploaded Image")

        image_col, detail_col = st.columns(
            [1.2, 1]
        )

        with image_col:

            st.image(
                image,
                caption="Water Image",
                use_container_width=True
            )

        with detail_col:

            st.markdown("### Image Details")

            st.write(
                f"**File:** {uploaded_file.name}"
            )

            st.write(
                f"**Width:** {image.width} pixels"
            )

            st.write(
                f"**Height:** {image.height} pixels"
            )

            st.write(
                f"**Format:** {uploaded_file.type}"
            )

        # ---------------------------------------------
        # IMAGE PROPERTIES
        # ---------------------------------------------

        st.divider()

        st.markdown("## 📊 Image Properties")

        properties = get_image_properties(image)

        col1, col2, col3, col4 = st.columns(4)

        col1.metric(
            "Brightness",
            properties["Brightness"]
        )

        col2.metric(
            "Contrast",
            properties["Contrast"]
        )

        col3.metric(
            "Saturation",
            properties["Saturation"]
        )

        col4.metric(
            "Sharpness",
            properties["Sharpness"]
        )

        with st.expander("View Complete Image Properties"):

            st.dataframe(
                pd.DataFrame(
                    list(properties.items()),
                    columns=["Property", "Value"]
                ),
                use_container_width=True,
                hide_index=True
            )

        # ---------------------------------------------
        # AI ANALYSIS
        # ---------------------------------------------

        st.divider()

        st.markdown("## 🤖 AI Water Image Analysis")

        with st.spinner(
            "Ocean Trace AI is analysing the uploaded image..."
        ):

            (
                results,
                top_category,
                top_score,
                pollution_score
            ) = analyze_water_image(image)

            description = generate_image_description(image)

        st.success("AI image analysis completed.")

        # ---------------------------------------------
        # RESULTS
        # ---------------------------------------------

        st.markdown("### AI Classification Results")

        r1, r2, r3 = st.columns(3)

        r1.metric(
            "Top Matching Category",
            top_category
        )

        r2.metric(
            "Top Similarity",
            f"{top_score:.2f}%"
        )

        r3.metric(
            "Pollution Category Similarity",
            f"{pollution_score:.2f}%"
        )

        st.markdown(
            textwrap.dedent(f"""
            <div class="ocean-status">
                <strong>AI Interpretation</strong><br>
                {get_interpretation(top_category)}
            </div>
            """),
            unsafe_allow_html=True
        )

        # ---------------------------------------------
        # IMAGE DESCRIPTION
        # ---------------------------------------------

        st.markdown("### 📝 AI Image Description")

        st.info(description)

        # ---------------------------------------------
        # CATEGORY COMPARISON
        # ---------------------------------------------

        st.markdown("### 📈 Water Category Comparison")

        st.dataframe(
            results,
            use_container_width=True,
            hide_index=True
        )

        st.markdown("### Category Similarity Chart")

        st.bar_chart(
            results.set_index("Category")["Similarity (%)"]
        )

        # ---------------------------------------------
        # ENVIRONMENTAL INTERPRETATION
        # ---------------------------------------------

        st.divider()

        st.markdown("## 🌍 Environmental Interpretation")

        if top_category in [
            "clear clean water",
            "a clean river or lake"
        ]:

            st.success(get_interpretation(top_category))

        else:

            st.warning(get_interpretation(top_category))

        # ---------------------------------------------
        # REPORT
        # ---------------------------------------------

        st.divider()

        st.markdown("## 📄 Water Analysis Report")

        report = generate_report(
            uploaded_file.name,
            description,
            top_category,
            top_score,
            pollution_score,
            properties
        )

        with st.expander("Preview Full Report", expanded=True):

            st.markdown(report)

        st.download_button(
            label="⬇️ Download Ocean Trace Report",
            data=report,
            file_name="Ocean_Trace_Analysis_Report.md",
            mime="text/markdown"
        )

        # ---------------------------------------------
        # LIMITATIONS
        # ---------------------------------------------

        st.divider()

        st.markdown("## ⚠️ Scientific Limitations")

        st.write(
            """
            Ocean Trace analyses visible image patterns. It does not
            directly measure water contamination.

            - CLIP similarity is not a verified pollution probability.
            - Natural sediment can make water look muddy.
            - Natural algae can change water colour.
            - Clear-looking water can still contain contaminants.
            - Laboratory testing is needed for actual water quality.
            """
        )

    except Exception as error:

        st.error(
            f"Image analysis failed: {error}"
        )

        st.info(
            "Check model dependencies and try uploading another image."
        )


else:

    # =================================================
    # EMPTY DASHBOARD
    # =================================================

    st.markdown(
        textwrap.dedent("""
        <div class="ocean-card">

            <h2>🌊 Explore Ocean Trace</h2>

            <p>
                Begin by uploading a water image.
                The application will generate an AI visual analysis.
            </p>

            <h3>Available Features</h3>

            <ul>
                <li>AI water image classification</li>
                <li>AI image description</li>
                <li>Image property analysis</li>
                <li>Water category similarity comparison</li>
                <li>Environmental interpretation</li>
                <li>Downloadable analysis report</li>
            </ul>

        </div>
        """),
        unsafe_allow_html=True
    )

    st.info(
        "Upload an image to start your Ocean Trace analysis."
    )


# =====================================================
# FOOTER
# =====================================================

st.divider()

st.markdown(
    textwrap.dedent("""
    <div style="
        text-align:center;
        padding:20px;
        background:rgba(30,64,175,0.15);
        border-radius:15px;
        border:1px solid #4F46E5;
    ">

        <h2 style="color:#A78BFA !important;">
            🌊 OCEAN TRACE
        </h2>

        <p>
            AI-Powered Water Pollution Image Analysis
        </p>

        <p>
            Python | Streamlit | CLIP | BLIP | OpenCV
        </p>

        <small>
            Visual analysis supports environmental observation;
            laboratory testing confirms water quality.
        </small>

    </div>
    """),
    unsafe_allow_html=True
)
