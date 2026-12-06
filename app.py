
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
/* Clean, readable Ocean Trace theme */
.stApp {
    background: linear-gradient(135deg, #071A33 0%, #0B2B50 55%, #172554 100%);
    color: #F8FAFC;
}

.block-container {
    max-width: 1120px;
    padding-top: 1.5rem;
    padding-bottom: 2.5rem;
    padding-left: 2rem;
    padding-right: 2rem;
}

/* Consistent typography and strong contrast */
html, body, [class*="css"] {
    font-family: Arial, Helvetica, sans-serif;
}

p, li, label, .stMarkdown, .stCaption {
    color: #EAF2FF !important;
    font-size: 17px !important;
    line-height: 1.65 !important;
}

h1, h2, h3, h4 {
    color: #FFFFFF !important;
    font-weight: 750 !important;
    line-height: 1.3 !important;
}

h2 {
    font-size: 27px !important;
    margin-top: 1.2rem !important;
    margin-bottom: 0.65rem !important;
}

h3 {
    font-size: 21px !important;
    margin-top: 1rem !important;
    margin-bottom: 0.5rem !important;
}

/* Main title */
.ocean-header {
    background: linear-gradient(110deg, #0B4770, #155E9A, #4338A8);
    border: 1px solid #60A5FA;
    border-radius: 18px;
    padding: 28px 24px;
    margin-bottom: 28px;
    box-shadow: 0 8px 24px rgba(0, 0, 0, 0.18);
}

/* Upload area */
[data-testid="stFileUploader"] {
    background: rgba(14, 55, 94, 0.72);
    border: 1px dashed #93C5FD;
    border-radius: 14px;
    padding: 18px;
}
[data-testid="stFileUploader"] section {
    background: transparent;
}

/* Metric cards */
[data-testid="stMetric"] {
    background: rgba(15, 57, 94, 0.88);
    border: 1px solid #477DAF;
    border-radius: 14px;
    padding: 16px 18px;
}
[data-testid="stMetricLabel"] {
    color: #DCEBFA !important;
    font-size: 15px !important;
}
[data-testid="stMetricValue"] {
    color: #FFFFFF !important;
    font-size: 25px !important;
}

/* AI interpretation */
.ocean-status {
    background: rgba(12, 74, 110, 0.58);
    border-left: 5px solid #38BDF8;
    border-radius: 10px;
    padding: 18px 20px;
    margin: 16px 0 22px 0;
    color: #F8FAFC;
    font-size: 17px;
    line-height: 1.7;
}

/* Tables and expanders */
[data-testid="stDataFrame"], [data-testid="stExpander"] {
    border: 1px solid #426B91;
    border-radius: 12px;
    overflow: hidden;
}
[data-testid="stExpander"] summary {
    color: #FFFFFF !important;
    font-size: 16px !important;
}

/* Buttons */
.stButton > button, .stDownloadButton > button {
    background: linear-gradient(90deg, #0369A1, #1D4ED8);
    color: #FFFFFF !important;
    border: 1px solid #93C5FD;
    border-radius: 10px;
    font-size: 16px;
    font-weight: 700;
    padding: 11px 20px;
}
.stButton > button:hover, .stDownloadButton > button:hover {
    background: linear-gradient(90deg, #075985, #4338CA);
    border-color: #DBEAFE;
}

/* Alerts and dividers */
[data-testid="stAlert"] {
    border-radius: 12px;
}
hr {
    border-color: #426B91;
    margin-top: 1.5rem;
    margin-bottom: 1.5rem;
}

/* Keep uploaded images within the content width */
[data-testid="stImage"] img {
    border-radius: 12px;
}

/* High-contrast text for every Streamlit component */
body, .stApp, [data-testid="stAppViewContainer"] {
    color: #F8FAFC !important;
}

.stMarkdown, .stMarkdown p, .stMarkdown li,
.stMarkdown span, .stMarkdown strong,
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p,
[data-testid="stText"], [data-testid="stWidgetLabel"],
[data-testid="stWidgetLabel"] p, label,
[data-testid="stFileUploader"] label,
[data-testid="stFileUploader"] small,
[data-testid="stFileUploader"] span,
[data-testid="stFileUploader"] p {
    color: #F8FAFC !important;
}

/* Clear headings */
h1, h2, h3, h4, h5, h6,
.stMarkdown h1, .stMarkdown h2, .stMarkdown h3 {
    color: #FFFFFF !important;
    text-shadow: none !important;
}

/* Make uploaded-file name, helper text and browse control readable */
[data-testid="stFileUploader"] {
    background: #12365B !important;
    border: 1px solid #8CCBFF !important;
}
[data-testid="stFileUploader"] button {
    background: #EAF4FF !important;
    color: #12304A !important;
    border: 1px solid #B7D9F5 !important;
    font-weight: 700 !important;
}
[data-testid="stFileUploader"] button * {
    color: #12304A !important;
}

/* Readable alerts, captions and expanders */
[data-testid="stAlert"], [data-testid="stAlert"] p,
[data-testid="stAlert"] span,
[data-testid="stExpander"] summary,
[data-testid="stExpander"] summary span {
    color: #FFFFFF !important;
}
[data-testid="stCaptionContainer"] {
    color: #DCEBFA !important;
}

/* Strong contrast for metric labels and values */
[data-testid="stMetricLabel"], [data-testid="stMetricLabel"] * {
    color: #EAF4FF !important;
}
[data-testid="stMetricValue"], [data-testid="stMetricValue"] * {
    color: #FFFFFF !important;
}

/* Ensure table text is not muted */
[data-testid="stDataFrame"], [data-testid="stTable"] {
    color: #FFFFFF !important;
}

/* Keep normal content readable inside report preview */
[data-testid="stExpander"] p,
[data-testid="stExpander"] li,
[data-testid="stExpander"] strong {
    color: #F8FAFC !important;
}

/* Placeholder and secondary text */
::placeholder {
    color: #526579 !important;
    opacity: 1 !important;
}


/* Underwater ocean theme with high-contrast readable text */
.stApp,
[data-testid="stAppViewContainer"],
[data-testid="stMain"] {
    background:
        radial-gradient(ellipse at 50% -15%, rgba(125, 211, 252, 0.42), transparent 42%),
        radial-gradient(ellipse at 12% 35%, rgba(14, 116, 144, 0.28), transparent 38%),
        linear-gradient(180deg, #062B46 0%, #073B5B 48%, #061F3A 100%) !important;
    color: #FFFFFF !important;
}

.block-container {
    background: transparent !important;
}

/* Main page text: white for strong contrast on deep-water background */
.stMarkdown, .stMarkdown p, .stMarkdown li,
.stMarkdown span, .stMarkdown strong,
p, li, label, small,
[data-testid="stCaptionContainer"],
[data-testid="stCaptionContainer"] p,
[data-testid="stWidgetLabel"],
[data-testid="stWidgetLabel"] p,
[data-testid="stText"] {
    color: #F8FAFC !important;
}

/* Clear white headings */
h1, h2, h3, h4, h5, h6,
.stMarkdown h1, .stMarkdown h2, .stMarkdown h3 {
    color: #FFFFFF !important;
    text-shadow: none !important;
}

/* Header panel */
.ocean-header {
    background: linear-gradient(115deg, #075985, #0E7490, #164E63) !important;
    border: 1px solid #7DD3FC !important;
    box-shadow: 0 8px 24px rgba(0, 0, 0, 0.22) !important;
}
.ocean-header h1, .ocean-header h2, .ocean-header p {
    color: #FFFFFF !important;
}

/* Light upload panel with dark, readable text */
[data-testid="stFileUploader"] {
    background: #E8F7FF !important;
    border: 1px solid #7DD3FC !important;
    border-radius: 14px;
}
[data-testid="stFileUploader"] label,
[data-testid="stFileUploader"] small,
[data-testid="stFileUploader"] span,
[data-testid="stFileUploader"] p {
    color: #102A43 !important;
}
[data-testid="stFileUploader"] button {
    background: #FFFFFF !important;
    color: #102A43 !important;
    border: 1px solid #287DA8 !important;
    font-weight: 700 !important;
}
[data-testid="stFileUploader"] button * {
    color: #102A43 !important;
}

/* Light metric cards with dark text */
[data-testid="stMetric"] {
    background: #E8F7FF !important;
    border: 1px solid #7DD3FC !important;
}
[data-testid="stMetricLabel"], [data-testid="stMetricLabel"] *,
[data-testid="stMetricValue"], [data-testid="stMetricValue"] * {
    color: #102A43 !important;
}

/* Interpretation panel */
.ocean-status {
    background: #E8F7FF !important;
    border-left: 5px solid #0284C7 !important;
    color: #102A43 !important;
}
.ocean-status strong {
    color: #082F49 !important;
}

/* Tables and report preview */
[data-testid="stDataFrame"],
[data-testid="stTable"],
[data-testid="stExpander"] {
    background: #F0FAFF !important;
    border: 1px solid #7DD3FC !important;
}
[data-testid="stExpander"] summary,
[data-testid="stExpander"] summary span,
[data-testid="stExpander"] p,
[data-testid="stExpander"] li,
[data-testid="stExpander"] strong {
    color: #102A43 !important;
}

/* Alerts */
[data-testid="stAlert"],
[data-testid="stAlert"] p,
[data-testid="stAlert"] span {
    color: #102A43 !important;
}

/* Buttons */
.stButton > button,
.stDownloadButton > button {
    background: #BAE6FD !important;
    color: #082F49 !important;
    border: 1px solid #7DD3FC !important;
    font-weight: 700 !important;
}
.stButton > button *,
.stDownloadButton > button * {
    color: #082F49 !important;
}
.stButton > button:hover,
.stDownloadButton > button:hover {
    background: #7DD3FC !important;
    border-color: #E0F2FE !important;
}

/* Dividers and optional sidebar */
hr {
    border-color: #4B9BBF !important;
}
[data-testid="stSidebar"] {
    background: #E8F7FF !important;
}
[data-testid="stSidebar"] * {
    color: #102A43 !important;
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
# MAIN HEADER
# =====================================================

st.markdown(
    textwrap.dedent("""
    <div class="ocean-header" style="text-align:center;">
        <h1 style="
            color:#FFFFFF !important;
            font-size:42px;
            font-weight:900;
            letter-spacing:2px;
            margin:0 0 10px 0;">
            🌊 OCEAN TRACE
        </h1>
        <h2 style="
            color:#DBEAFE !important;
            font-size:23px;
            font-weight:600;
            margin:0 0 12px 0;">
            AI-Powered Water Pollution Detection
        </h2>
        <p style="
            color:#E0F2FE;
            font-size:16px;
            line-height:1.6;
            max-width:720px;
            margin:0 auto;">
            Intelligent water image analysis and environmental visual monitoring.
        </p>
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
