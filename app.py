
import cv2
import numpy as np
import pandas as pd
import streamlit as st

from PIL import Image
from transformers import pipeline
from datetime import datetime


# =====================================================
# 1. STREAMLIT CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="Occaran Trace",
    page_icon="🌍",
    layout="wide"
)


# =====================================================
# 2. CUSTOM CSS
# =====================================================

st.markdown("""
<style>

.main-title {
    color: #126782;
    font-size: 42px;
    font-weight: bold;
}

.subtitle {
    color: #6b7280;
    font-size: 18px;
}

.warning-box {
    background-color: #fff8df;
    border-left: 6px solid #e0ad00;
    border-radius: 8px;
    padding: 15px;
    color: #684f00;
}

.result-clear {
    background-color: #e8f7ed;
    border-left: 6px solid #2e9d55;
    border-radius: 10px;
    padding: 18px;
    color: #176b35;
    font-size: 23px;
    font-weight: bold;
}

.result-pollution {
    background-color: #fff0e6;
    border-left: 6px solid #e87527;
    border-radius: 10px;
    padding: 18px;
    color: #9c4413;
    font-size: 23px;
    font-weight: bold;
}

</style>
""", unsafe_allow_html=True)


# =====================================================
# 3. LOAD HUGGING FACE MODELS
# =====================================================

@st.cache_resource
def load_huggingface_models():

    clip_classifier = pipeline(
        "zero-shot-image-classification",
        model="openai/clip-vit-base-patch32"
    )

    blip_captioner = pipeline(
        "image-to-text",
        model="Salesforce/blip-image-captioning-base"
    )

    return clip_classifier, blip_captioner


# =====================================================
# 4. IMAGE FEATURE EXTRACTION
# =====================================================

def calculate_image_features(image):

    rgb_array = np.array(image.convert("RGB"))

    gray_image = cv2.cvtColor(
        rgb_array,
        cv2.COLOR_RGB2GRAY
    )

    hsv_image = cv2.cvtColor(
        rgb_array,
        cv2.COLOR_RGB2HSV
    )

    brightness = float(np.mean(gray_image))

    contrast = float(np.std(gray_image))

    saturation = float(np.mean(hsv_image[:, :, 1]))

    sharpness = float(
        cv2.Laplacian(
            gray_image,
            cv2.CV_64F
        ).var()
    )

    return {
        "brightness": brightness,
        "contrast": contrast,
        "saturation": saturation,
        "sharpness": sharpness
    }


# =====================================================
# 5. NORMALIZATION
# =====================================================

def normalize(value, minimum, maximum):

    if maximum == minimum:
        return 0.0

    score = (
        (value - minimum)
        / (maximum - minimum)
    ) * 100

    return max(0.0, min(100.0, score))


# =====================================================
# 6. VISUAL HAZE SCORE
# =====================================================

def calculate_visual_haze_score(features):

    contrast = features["contrast"]
    saturation = features["saturation"]
    sharpness = features["sharpness"]
    brightness = features["brightness"]

    low_contrast = 100 - normalize(
        contrast, 15, 80
    )

    low_saturation = 100 - normalize(
        saturation, 20, 180
    )

    low_sharpness = 100 - normalize(
        sharpness, 20, 1200
    )

    brightness_penalty = 0

    if brightness < 35 or brightness > 235:
        brightness_penalty = 15

    score = (
        low_contrast * 0.40
        + low_saturation * 0.30
        + low_sharpness * 0.25
        + brightness_penalty * 0.05
    )

    return round(
        max(0, min(100, score)),
        2
    )


# =====================================================
# 7. HUGGING FACE AI ANALYSIS
# =====================================================

def analyze_with_huggingface(
    image,
    clip_classifier,
    blip_captioner
):

    candidate_labels = [
        "a clear outdoor weather scene",
        "an image with air pollution",
        "a hazy or smoggy scene",
        "a smoky outdoor scene",
        "a foggy weather scene",
        "a dusty outdoor scene",
        "a rainy weather scene"
    ]

    classification_results = clip_classifier(
        image,
        candidate_labels=candidate_labels
    )

    classification_results = sorted(
        classification_results,
        key=lambda result: result["score"],
        reverse=True
    )

    caption_results = blip_captioner(image)

    if caption_results:
        caption = caption_results[0]["generated_text"]
    else:
        caption = "No description generated."

    top_result = classification_results[0]

    top_label = top_result["label"]

    top_confidence = round(
        top_result["score"] * 100,
        2
    )

    pollution_terms = [
        "pollution",
        "hazy",
        "smoggy",
        "smoky",
        "dusty"
    ]

    ai_detected_haze = any(
        term in top_label.lower()
        for term in pollution_terms
    )

    if ai_detected_haze:
        ai_classification = "Possible Pollution / Haze"
    else:
        ai_classification = "Clear or Non-Polluted Appearance"

    return {
        "results": classification_results,
        "caption": caption,
        "top_label": top_label,
        "top_confidence": top_confidence,
        "ai_classification": ai_classification
    }


# =====================================================
# 8. FINAL RESULT CALCULATION
# =====================================================

def create_final_result(visual_score, ai_analysis):

    pollution_labels = [
        "air pollution",
        "hazy",
        "smoggy",
        "smoky",
        "dusty"
    ]

    ai_pollution_confidence = 0.0

    for result in ai_analysis["results"]:

        label = result["label"].lower()

        if any(
            term in label
            for term in pollution_labels
        ):

            ai_pollution_confidence = max(
                ai_pollution_confidence,
                result["score"] * 100
            )

    combined_score = (
        visual_score * 0.60
        + ai_pollution_confidence * 0.40
    )

    combined_score = round(
        max(0, min(100, combined_score)),
        2
    )

    if combined_score >= 55:

        classification = "Possible Pollution / Haze"

        recommendation = (
            "The image contains visual characteristics that may "
            "indicate haze, smoke, dust, or reduced visibility. "
            "Check official AQI data before making health-related decisions."
        )

    else:

        classification = "Clear Image"

        recommendation = (
            "The image appears visually clear. This result does not "
            "prove that the air is pollution-free."
        )

    return {
        "classification": classification,
        "combined_score": combined_score,
        "ai_pollution_confidence": round(
            ai_pollution_confidence, 2
        ),
        "recommendation": recommendation
    }


# =====================================================
# 9. REPORT GENERATION
# =====================================================

def create_report(
    filename,
    features,
    visual_score,
    ai_analysis,
    final_result
):

    timestamp = datetime.now().strftime(
        "%Y-%m-%d %H:%M:%S"
    )

    report = f"""
# Occaran Trace Analysis Report

## Analysis Information

- Date and time: {timestamp}
- Image filename: {filename}
- Final classification: {final_result["classification"]}
- Combined haze score: {final_result["combined_score"]}/100

## Visual Image Features

| Feature | Value |
|---|---:|
| Brightness | {features["brightness"]:.2f} |
| Contrast | {features["contrast"]:.2f} |
| Saturation | {features["saturation"]:.2f} |
| Sharpness | {features["sharpness"]:.2f} |
| Visual haze score | {visual_score:.2f}/100 |

## Hugging Face AI Analysis

- Top AI label: {ai_analysis["top_label"]}
- Top label confidence: {ai_analysis["top_confidence"]:.2f}%
- AI pollution confidence: {final_result["ai_pollution_confidence"]:.2f}%
- Image description: {ai_analysis["caption"]}

## Interpretation

{final_result["recommendation"]}

## Limitations

This application performs experimental visual analysis.
It does not measure PM2.5, PM10, CO, NO2, O3 or official AQI.

Fog, rain, lighting, shadows, camera quality and image
compression may affect results.

Use official air-quality monitoring stations for
health-related decisions.
"""

    return report


# =====================================================
# 10. DASHBOARD HEADER
# =====================================================

st.markdown(
    '<div class="main-title">🌍 Occaran Trace Dashboard</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">AI-assisted weather image pollution and haze analysis</div>',
    unsafe_allow_html=True
)

st.markdown("""
<div class="warning-box">
<strong>Important:</strong>
This application estimates visual haze characteristics from images.
It is not an official AQI monitoring system.
</div>
""", unsafe_allow_html=True)

st.write("")


# =====================================================
# 11. IMAGE UPLOAD
# =====================================================

uploaded_file = st.file_uploader(
    "Upload an outdoor or weather image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is None:

    st.info("Upload an image to start the analysis.")

    st.stop()


# =====================================================
# 12. PROCESS IMAGE
# =====================================================

try:

    image = Image.open(uploaded_file).convert("RGB")

    with st.spinner("Loading Hugging Face AI models..."):

        clip_classifier, blip_captioner = (
            load_huggingface_models()
        )

    with st.spinner("Analyzing your image..."):

        features = calculate_image_features(image)

        visual_score = calculate_visual_haze_score(
            features
        )

        ai_analysis = analyze_with_huggingface(
            image,
            clip_classifier,
            blip_captioner
        )

        final_result = create_final_result(
            visual_score,
            ai_analysis
        )

except Exception as error:

    st.error(f"Unable to process the image: {error}")

    st.stop()


# =====================================================
# 13. DISPLAY IMAGE AND RESULT
# =====================================================

image_column, result_column = st.columns([1.1, 1])

with image_column:

    st.subheader("Uploaded Image")

    st.image(
        image,
        caption=uploaded_file.name,
        use_container_width=True
    )

with result_column:

    st.subheader("Analysis Result")

    if final_result["classification"] == "Clear Image":

        st.markdown(
            f"""
            <div class="result-clear">
                ✅ Clear Image<br>
                <small>
                Combined haze score:
                {final_result["combined_score"]}/100
                </small>
            </div>
            """,
            unsafe_allow_html=True
        )

    else:

        st.markdown(
            f"""
            <div class="result-pollution">
                ⚠️ Possible Pollution / Haze<br>
                <small>
                Combined haze score:
                {final_result["combined_score"]}/100
                </small>
            </div>
            """,
            unsafe_allow_html=True
        )

    st.write(final_result["recommendation"])


st.divider()


# =====================================================
# 14. VISUAL IMAGE METRICS
# =====================================================

st.subheader("Visual Image Metrics")

metric_1, metric_2, metric_3, metric_4 = st.columns(4)

with metric_1:
    st.metric(
        "Brightness",
        f"{features['brightness']:.2f}"
    )

with metric_2:
    st.metric(
        "Contrast",
        f"{features['contrast']:.2f}"
    )

with metric_3:
    st.metric(
        "Saturation",
        f"{features['saturation']:.2f}"
    )

with metric_4:
    st.metric(
        "Sharpness",
        f"{features['sharpness']:.2f}"
    )


st.divider()


# =====================================================
# 15. SCORES AND AI DESCRIPTION
# =====================================================

score_column, caption_column = st.columns(2)

with score_column:

    st.subheader("Haze Scores")

    st.metric(
        "Rule-Based Visual Score",
        f"{visual_score}/100"
    )

    st.metric(
        "AI Pollution Confidence",
        f"{final_result['ai_pollution_confidence']:.2f}%"
    )

    st.metric(
        "Combined Score",
        f"{final_result['combined_score']}/100"
    )

with caption_column:

    st.subheader("AI-Generated Description")

    st.info(ai_analysis["caption"])

    st.write("**Top Hugging Face classification:**")

    st.write(ai_analysis["top_label"])

    st.write(
        f"**Top-label confidence:** "
        f"{ai_analysis['top_confidence']:.2f}%"
    )


st.divider()


# =====================================================
# 16. CLASSIFICATION TABLE
# =====================================================

st.subheader("Hugging Face Classification Results")

classification_table = pd.DataFrame([
    {
        "Description": result["label"],
        "Confidence (%)": round(
            result["score"] * 100, 2
        )
    }
    for result in ai_analysis["results"]
])

st.dataframe(
    classification_table,
    use_container_width=True,
    hide_index=True
)


st.divider()


# =====================================================
# 17. DOWNLOAD REPORT
# =====================================================

report = create_report(
    uploaded_file.name,
    features,
    visual_score,
    ai_analysis,
    final_result
)

st.subheader("Download Analysis Report")

st.download_button(
    label="📄 Download Analysis Report",
    data=report,
    file_name="occaran_trace_analysis_report.md",
    mime="text/markdown"
)


# =====================================================
# 18. DISCLAIMER
# =====================================================

st.markdown("""
<div class="warning-box">
<strong>Disclaimer:</strong>
A visual model cannot measure actual pollutant concentrations.
Always verify air-quality conditions using official AQI data
and calibrated environmental sensors.
</div>
""", unsafe_allow_html=True)







 

   

     



