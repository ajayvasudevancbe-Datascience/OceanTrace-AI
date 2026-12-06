
import streamlit as st
import numpy as np
import pandas as pd
import cv2
import torch

from PIL import Image
from datetime import datetime

from transformers import (
    CLIPModel,
    CLIPProcessor,
    BlipProcessor,
    BlipForConditionalGeneration
)


# ============================================================
# 1. STREAMLIT CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Occaran Trace",
    page_icon="🌍",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================
# 2. CUSTOM CSS
# ============================================================

st.markdown("""
<style>

.main-title {
    color: #126782;
    font-size: 40px;
    font-weight: 700;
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
    font-size: 22px;
    font-weight: bold;
}

.result-pollution {
    background-color: #fff0e6;
    border-left: 6px solid #e87527;
    border-radius: 10px;
    padding: 18px;
    color: #9c4413;
    font-size: 22px;
    font-weight: bold;
}

</style>
""", unsafe_allow_html=True)


# ============================================================
# 3. DEVICE CONFIGURATION
# ============================================================

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ============================================================
# 4. LOAD HUGGING FACE MODELS
# ============================================================

@st.cache_resource
def load_huggingface_models():

    # CLIP model
    clip_processor = CLIPProcessor.from_pretrained(
        "openai/clip-vit-base-patch32"
    )

    clip_model = CLIPModel.from_pretrained(
        "openai/clip-vit-base-patch32"
    )

    clip_model.to(DEVICE)
    clip_model.eval()

    # BLIP model
    blip_processor = BlipProcessor.from_pretrained(
        "Salesforce/blip-image-captioning-base"
    )

    blip_model = BlipForConditionalGeneration.from_pretrained(
        "Salesforce/blip-image-captioning-base"
    )

    blip_model.to(DEVICE)
    blip_model.eval()

    return (
        clip_processor,
        clip_model,
        blip_processor,
        blip_model
    )


# ============================================================
# 5. IMAGE FEATURE EXTRACTION
# ============================================================

def calculate_image_features(image):

    rgb_array = np.array(
        image.convert("RGB")
    )

    gray_image = cv2.cvtColor(
        rgb_array,
        cv2.COLOR_RGB2GRAY
    )

    hsv_image = cv2.cvtColor(
        rgb_array,
        cv2.COLOR_RGB2HSV
    )

    brightness = float(
        np.mean(gray_image)
    )

    contrast = float(
        np.std(gray_image)
    )

    saturation = float(
        np.mean(hsv_image[:, :, 1])
    )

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


# ============================================================
# 6. NORMALIZATION
# ============================================================

def normalize(value, minimum, maximum):

    if maximum == minimum:
        return 0.0

    score = (
        (value - minimum)
        / (maximum - minimum)
    ) * 100

    return max(
        0.0,
        min(100.0, score)
    )


# ============================================================
# 7. VISUAL HAZE SCORE
# ============================================================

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


# ============================================================
# 8. CLIP IMAGE CLASSIFICATION
# ============================================================

def classify_image_with_clip(
    image,
    clip_processor,
    clip_model
):

    candidate_labels = [
        "a clear outdoor weather scene",
        "an image with air pollution",
        "a hazy or smoggy outdoor scene",
        "a smoky outdoor scene",
        "a foggy weather scene",
        "a dusty outdoor scene",
        "a rainy weather scene"
    ]

    inputs = clip_processor(
        text=candidate_labels,
        images=image,
        return_tensors="pt",
        padding=True
    )

    inputs = {
        key: value.to(DEVICE)
        for key, value in inputs.items()
    }

    with torch.no_grad():

        outputs = clip_model(**inputs)

        probabilities = outputs.logits_per_image.softmax(
            dim=1
        )[0]

    results = []

    for label, score in zip(
        candidate_labels,
        probabilities
    ):

        results.append({
            "label": label,
            "score": float(score.item())
        })

    results.sort(
        key=lambda item: item["score"],
        reverse=True
    )

    return results


# ============================================================
# 9. BLIP IMAGE DESCRIPTION
# ============================================================

def generate_image_caption(
    image,
    blip_processor,
    blip_model
):

    inputs = blip_processor(
        images=image,
        return_tensors="pt"
    )

    inputs = {
        key: value.to(DEVICE)
        for key, value in inputs.items()
    }

    with torch.no_grad():

        generated_ids = blip_model.generate(
            **inputs,
            max_new_tokens=60
        )

    caption = blip_processor.decode(
        generated_ids[0],
        skip_special_tokens=True
    )

    return caption


# ============================================================
# 10. COMBINE HUGGING FACE ANALYSIS
# ============================================================

def analyze_with_huggingface(
    image,
    clip_processor,
    clip_model,
    blip_processor,
    blip_model
):

    classification_results = classify_image_with_clip(
        image,
        clip_processor,
        clip_model
    )

    caption = generate_image_caption(
        image,
        blip_processor,
        blip_model
    )

    top_result = classification_results[0]

    top_label = top_result["label"]

    top_confidence = round(
        top_result["score"] * 100,
        2
    )

    pollution_terms = [
        "air pollution",
        "hazy",
        "smoggy",
        "smoky",
        "dusty"
    ]

    ai_pollution_similarity = 0.0

    for result in classification_results:

        label = result["label"].lower()

        if any(
            term in label
            for term in pollution_terms
        ):

            ai_pollution_similarity = max(
                ai_pollution_similarity,
                result["score"] * 100
            )

    return {
        "results": classification_results,
        "caption": caption,
        "top_label": top_label,
        "top_confidence": top_confidence,
        "ai_pollution_similarity": round(
            ai_pollution_similarity, 2
        )
    }


# ============================================================
# 11. FINAL RESULT
# ============================================================

def create_final_result(
    visual_score,
    ai_analysis
):

    ai_similarity = ai_analysis[
        "ai_pollution_similarity"
    ]

    combined_score = (
        visual_score * 0.60
        + ai_similarity * 0.40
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
            "Check official AQI data for actual air-quality conditions."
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
        "recommendation": recommendation
    }


# ============================================================
# 12. GENERATE ANALYSIS REPORT
# ============================================================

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
# 🌍 Occaran Trace Analysis Report

## 1. Analysis Information

- Date and Time: {timestamp}
- Image Name: {filename}
- Classification: {final_result["classification"]}
- Combined Visual Analysis Score: {final_result["combined_score"]}/100

## 2. Image Features

| Feature | Value |
|---|---:|
| Brightness | {features["brightness"]:.2f} |
| Contrast | {features["contrast"]:.2f} |
| Saturation | {features["saturation"]:.2f} |
| Sharpness | {features["sharpness"]:.2f} |
| Visual Haze Score | {visual_score:.2f}/100 |

## 3. Hugging Face Analysis

- CLIP Top Label: {ai_analysis["top_label"]}
- CLIP Top Label Score: {ai_analysis["top_confidence"]:.2f}%
- AI Pollution Similarity: {ai_analysis["ai_pollution_similarity"]:.2f}%
- BLIP Image Description: {ai_analysis["caption"]}

## 4. Interpretation

{final_result["recommendation"]}

## 5. Classification Results

| Description | CLIP Score (%) |
|---|---:|
"""

    for result in ai_analysis["results"]:

        report += (
            f'| {result["label"]} | '
            f'{result["score"] * 100:.2f} |\\n'
        )

    report += """

## 6. Model Information

- CLIP: openai/clip-vit-base-patch32
- BLIP: Salesforce/blip-image-captioning-base
- Image Processing: OpenCV
- Dashboard: Streamlit

## 7. Limitations

This project performs experimental visual image analysis.

It does not directly measure:

- PM2.5
- PM10
- Carbon Monoxide
- Nitrogen Dioxide
- Ozone
- Official AQI

Fog, rain, lighting, shadows, camera quality, and image
compression can affect the analysis.

CLIP scores represent relative similarity among the
provided candidate descriptions, not verified pollution
probabilities.

For health-related decisions, use official air-quality
monitoring stations and calibrated environmental sensors.
"""

    return report


# ============================================================
# 13. DASHBOARD HEADER
# ============================================================

st.markdown(
    '<div class="main-title">🌍 Occaran Trace Dashboard</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'AI-assisted weather image pollution and haze analysis'
    '</div>',
    unsafe_allow_html=True
)

st.markdown("""
<div class="warning-box">
<strong>Important:</strong>
This system analyses visual characteristics in uploaded images.
It is not an official AQI monitoring system.
</div>
""", unsafe_allow_html=True)


# ============================================================
# 14. IMAGE UPLOAD
# ============================================================

st.subheader("Upload Weather Image")

uploaded_file = st.file_uploader(
    "Choose an outdoor or weather image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is None:

    st.info(
        "Please upload an image to begin the analysis."
    )

    st.stop()


# ============================================================
# 15. PROCESS IMAGE
# ============================================================

try:

    image = Image.open(
        uploaded_file
    ).convert("RGB")

    with st.spinner(
        "Loading CLIP and BLIP Hugging Face models..."
    ):

        (
            clip_processor,
            clip_model,
            blip_processor,
            blip_model
        ) = load_huggingface_models()

    with st.spinner(
        "Analyzing your image..."
    ):

        features = calculate_image_features(
            image
        )

        visual_score = calculate_visual_haze_score(
            features
        )

        ai_analysis = analyze_with_huggingface(
            image,
            clip_processor,
            clip_model,
            blip_processor,
            blip_model
        )

        final_result = create_final_result(
            visual_score,
            ai_analysis
        )

except Exception as error:

    st.error(
        f"Unable to process the image: {error}"
    )

    st.stop()


# ============================================================
# 16. IMAGE AND RESULT DISPLAY
# ============================================================

image_column, result_column = st.columns(
    [1.1, 1]
)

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
            Combined Score:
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
            Combined Score:
            {final_result["combined_score"]}/100
            </small>
            </div>
            """,
            unsafe_allow_html=True
        )

    st.write(
        final_result["recommendation"]
    )


st.divider()


# ============================================================
# 17. VISUAL IMAGE METRICS
# ============================================================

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


# ============================================================
# 18. ANALYSIS SCORES AND DESCRIPTION
# ============================================================

score_column, caption_column = st.columns(2)

with score_column:

    st.subheader("Analysis Scores")

    st.metric(
        "Rule-Based Visual Haze Score",
        f"{visual_score}/100"
    )

    st.metric(
        "CLIP Pollution Similarity",
        f"{ai_analysis['ai_pollution_similarity']:.2f}%"
    )

    st.metric(
        "Combined Analysis Score",
        f"{final_result['combined_score']}/100"
    )

with caption_column:

    st.subheader("BLIP Image Description")

    st.info(
        ai_analysis["caption"]
    )

    st.write("**Top CLIP Classification:**")

    st.write(
        ai_analysis["top_label"]
    )

    st.write(
        f"**CLIP Score:** "
        f"{ai_analysis['top_confidence']:.2f}%"
    )


st.divider()


# ============================================================
# 19. CLIP CLASSIFICATION TABLE
# ============================================================

st.subheader("Hugging Face CLIP Classification Results")

classification_table = pd.DataFrame([
    {
        "Image Description": result["label"],
        "Similarity Score (%)": round(
            result["score"] * 100,
            2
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


# ============================================================
# 20. DOWNLOAD REPORT
# ============================================================

st.subheader("Download Analysis Report")

report = create_report(
    uploaded_file.name,
    features,
    visual_score,
    ai_analysis,
    final_result
)

st.download_button(
    label="📄 Download Analysis Report",
    data=report,
    file_name="occaran_trace_analysis_report.md",
    mime="text/markdown"
)


# ============================================================
# 21. DISCLAIMER
# ============================================================

st.markdown("""
<div class="warning-box">
<strong>Disclaimer:</strong>
This application performs experimental visual analysis.
It cannot measure actual pollutant concentrations or official AQI.
Always verify air quality using official monitoring data.
</div>
""", unsafe_allow_html=True)
