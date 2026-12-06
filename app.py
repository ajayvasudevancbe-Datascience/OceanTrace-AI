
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
    initial_sidebar_state="collapsed"
)


# =====================================================
# OCEAN TRACE THEME
# =====================================================

st.markdown("""
<style>
/* Ocean Trace — fixed, calm, high-contrast colour system */
:root {
    --ocean-ink: #163247;
    --ocean-muted: #496477;
    --ocean-deep: #073B4C;
    --ocean-teal: #087E8B;
    --ocean-accent: #19A7A1;
    --ocean-line: #C9DDE5;
    --ocean-page: #F2F8FA;
    --ocean-card: #FFFFFF;
    --ocean-soft: #E4F3F6;
}
.stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] {
    background: var(--ocean-page) !important;
    color: var(--ocean-ink) !important;
}
.block-container {
    width: 100% !important;
    max-width: none !important;
    box-sizing: border-box;
    padding-top: 2.5rem; /* shift header and all page content slightly downward */
    padding-bottom: 2.5rem;
    padding-left: 2.5rem;
    padding-right: 2.5rem;
}
html, body, [class*="css"] {
    font-family: Arial, Helvetica, sans-serif;
}
.stMarkdown, .stMarkdown p, .stMarkdown li, .stMarkdown span,
.stMarkdown strong, p, li, label, small,
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p,
[data-testid="stWidgetLabel"], [data-testid="stWidgetLabel"] p,
[data-testid="stText"] {
    color: var(--ocean-ink) !important;
    font-size: 16px;
    line-height: 1.65;
}
h1, h2, h3, h4, h5, h6,
.stMarkdown h1, .stMarkdown h2, .stMarkdown h3 {
    color: var(--ocean-deep) !important;
    font-weight: 750 !important;
    line-height: 1.3 !important;
    text-shadow: none !important;
}
h2 { font-size: 27px !important; margin-top: 1.2rem !important; }
h3 { font-size: 21px !important; margin-top: 1rem !important; }

/* Complete four-sided Ocean Trace header card — no clipped outer outline */
.ocean-header {
    position: relative;
    isolation: isolate;
    display: block;
    box-sizing: border-box;
    width: calc(100% - 20px);
    min-height: 190px;
    margin: 18px 10px 34px !important;
    padding: 34px 40px !important;
    overflow: hidden;
    background: linear-gradient(135deg, #EAF8FA 0%, #D9F0F3 52%, #C8E8EC 100%) !important;
    border: 2px solid #087E8B !important;
    border-radius: 20px !important;
    box-shadow:
        0 0 0 5px #FFFFFF,
        0 0 0 7px #9BCFD4,
        0 10px 26px rgba(7,59,76,.12) !important;
    text-align: left;
    transition: background .28s ease, box-shadow .28s ease, transform .28s ease;
}
.ocean-header::after {
    content: "";
    position: absolute;
    z-index: -1;
    width: 190px;
    height: 190px;
    right: 20px;
    top: 50%;
    transform: translateY(-50%);
    border: 2px solid rgba(8,126,139,.20);
    border-radius: 50%;
    box-shadow: 0 0 0 18px rgba(8,126,139,.05), 0 0 0 40px rgba(8,126,139,.035);
    pointer-events: none;
    transition: transform .3s ease, border-color .3s ease;
}
.ocean-header:hover {
    background: linear-gradient(135deg, #DDF5F6 0%, #CBECEF 52%, #B8E3E8 100%) !important;
    border-color: #056B78 !important;
    box-shadow:
        0 0 0 5px #FFFFFF,
        0 0 0 7px #58AEB6,
        0 15px 34px rgba(8,126,139,.20) !important;
    transform: translateY(-2px);
}
.ocean-header:hover::after {
    transform: translateY(-50%) scale(1.08);
    border-color: rgba(8,126,139,.34);
}
.ocean-header .header-kicker {
    position: relative;
    z-index: 1;
    display: inline-block;
    color: #163247 !important;
    background: rgba(255,255,255,.92) !important;
    border: 1px solid #80BFC5 !important;
    border-radius: 999px;
    padding: 6px 12px;
    margin: 0 0 12px 1px;
    font-size: 11px !important;
    font-weight: 800 !important;
    letter-spacing: 1.2px;
}
.ocean-header h1 {
    position: relative;
    z-index: 1;
    color: #000000 !important;
    font-size: 38px !important;
    font-weight: 850 !important;
    line-height: 1.15 !important;
    margin: 0 0 8px 0 !important;
}
.ocean-header h2 {
    position: relative;
    z-index: 1;
    color: #000000 !important;
    font-size: 20px !important;
    font-weight: 750 !important;
    margin: 0 0 7px 0 !important;
}
.ocean-header p {
    position: relative;
    z-index: 1;
    color: #000000 !important;
    font-size: 15px !important;
    line-height: 1.55 !important;
    margin: 0 !important;
}
@media (max-width: 640px) {
    .ocean-header {
        width: calc(100% - 16px);
        min-height: 0;
        padding: 24px 20px !important;
        margin: 16px 8px 30px !important;
        border-radius: 16px !important;
        box-shadow: 0 0 0 3px #FFFFFF, 0 0 0 5px #9BCFD4, 0 8px 20px rgba(7,59,76,.12) !important;
    }
    .ocean-header h1 { font-size: 29px !important; }
    .ocean-header h2 { font-size: 17px !important; }
    .ocean-header p { font-size: 14px !important; }
    .ocean-header::after { right: -35px; top: 50%; width: 130px; height: 130px; }
}
/* Upload area */
[data-testid="stFileUploader"] {
    background: var(--ocean-soft) !important;
    border: 1px dashed #58AEB6 !important;
    border-radius: 14px;
    padding: 16px;
}
[data-testid="stFileUploader"] section { background: transparent !important; }
[data-testid="stFileUploader"] label,
[data-testid="stFileUploader"] small,
[data-testid="stFileUploader"] span,
[data-testid="stFileUploader"] p {
    color: var(--ocean-ink) !important;
}
[data-testid="stFileUploader"] button {
    background: #FFFFFF !important;
    color: var(--ocean-deep) !important;
    border: 1px solid #80BFC5 !important;
    font-weight: 700 !important;
}
[data-testid="stFileUploader"] button * { color: var(--ocean-deep) !important; }

/* Metric cards */
[data-testid="stMetric"] {
    background: var(--ocean-card) !important;
    border: 1px solid var(--ocean-line) !important;
    border-radius: 14px;
    padding: 16px 18px;
    box-shadow: 0 3px 12px rgba(7, 59, 76, 0.05);
}
[data-testid="stMetricLabel"], [data-testid="stMetricLabel"] *,
[data-testid="stMetricValue"], [data-testid="stMetricValue"] * {
    color: var(--ocean-deep) !important;
}

/* AI interpretation panel */
.ocean-status {
    background: var(--ocean-soft) !important;
    border: 1px solid #B8DDE1;
    border-left: 5px solid var(--ocean-teal) !important;
    border-radius: 10px;
    padding: 18px 20px;
    margin: 16px 0 22px;
    color: var(--ocean-ink) !important;
    font-size: 16px;
    line-height: 1.7;
}
.ocean-status strong { color: var(--ocean-deep) !important; }

/* Tables, expanders and report */
[data-testid="stDataFrame"], [data-testid="stTable"],
[data-testid="stExpander"] {
    background: var(--ocean-card) !important;
    border: 1px solid var(--ocean-line) !important;
    border-radius: 12px;
    overflow: hidden;
}
[data-testid="stExpander"] summary,
[data-testid="stExpander"] summary span,
[data-testid="stExpander"] p,
[data-testid="stExpander"] li,
[data-testid="stExpander"] strong {
    color: var(--ocean-ink) !important;
}
[data-testid="stDataFrame"], [data-testid="stTable"] { color: var(--ocean-ink) !important; }

/* Buttons */
.stButton > button, .stDownloadButton > button {
    background: var(--ocean-teal) !important;
    color: #FFFFFF !important;
    border: 1px solid var(--ocean-teal) !important;
    border-radius: 10px;
    font-size: 16px;
    font-weight: 700;
    padding: 10px 18px;
}
.stButton > button *, .stDownloadButton > button * { color: #FFFFFF !important; }
.stButton > button:hover, .stDownloadButton > button:hover {
    background: var(--ocean-deep) !important;
    border-color: var(--ocean-deep) !important;
}

/* Alerts, captions and separators */
[data-testid="stAlert"] { border-radius: 12px; }
[data-testid="stAlert"] p, [data-testid="stAlert"] span { color: var(--ocean-ink) !important; }
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p {
    color: var(--ocean-muted) !important;
}
hr { border-color: var(--ocean-line) !important; margin: 1.5rem 0; }
[data-testid="stImage"] img { border-radius: 12px; }
[data-testid="stSidebar"] { background: #E8F3F5 !important; }
[data-testid="stSidebar"] * { color: var(--ocean-ink) !important; }
::placeholder { color: #607887 !important; opacity: 1 !important; }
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
# MAIN HEADER
# =====================================================

st.markdown(
    textwrap.dedent("""
    <div class="ocean-header">
        <div class="header-kicker">WATER INTELLIGENCE PLATFORM</div>
        <h1>🌊 OCEAN TRACE</h1>
        <h2>AI-Powered Water Pollution Detection</h2>
        <p>Analyze water images and explore visual indicators of possible pollution.</p>
    </div>
    """),
    unsafe_allow_html=True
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
            "Combined Pollution-Label Similarity",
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

        st.caption("Scores show relative matches among the selected labels. They are not measured pollution levels or safety probabilities.")

        st.bar_chart(
            results.set_index("Category")["Similarity (%)"]
        )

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

    st.info(
        "Upload a JPG, JPEG or PNG water image above to begin AI visual analysis."
    )
