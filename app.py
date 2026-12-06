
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
    page_title="Occaran Trace - Water Pollution Analyzer",
    page_icon="💧",
    layout="wide"
)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ============================================================
# 2. CUSTOM CSS
# ============================================================

st.markdown("""
<style>

.title {
    color: #087f8c;
    font-size: 40px;
    font-weight: bold;
}

.subtitle {
    color: #64748b;
    font-size: 18px;
}

.clean-result {
    background-color: #e8f8ef;
    border-left: 6px solid #249653;
    border-radius: 10px;
    padding: 18px;
    color: #166534;
    font-size: 22px;
    font-weight: bold;
}

.polluted-result {
    background-color: #fff0e6;
    border-left: 6px solid #dc6b20;
    border-radius: 10px;
    padding: 18px;
    color: #9a3412;
    font-size: 22px;
    font-weight: bold;
}

.disclaimer {
    background-color: #fff8df;
    border-left: 6px solid #d49d00;
    border-radius: 8px;
    padding: 15px;
    color: #684f00;
}

</style>
""", unsafe_allow_html=True)


# ============================================================
# 3. LOAD HUGGING FACE MODELS
# ============================================================

@st.cache_resource
def load_models():

    clip_processor = CLIPProcessor.from_pretrained(
        "openai/clip-vit-base-patch32"
    )

    clip_model = CLIPModel.from_pretrained(
        "openai/clip-vit-base-patch32"
    )

    blip_processor = BlipProcessor.from_pretrained(
        "Salesforce/blip-image-captioning-base"
    )

    blip_model = BlipForConditionalGeneration.from_pretrained(
        "Salesforce/blip-image-captioning-base"
    )

    clip_model.to(DEVICE)
    blip_model.to(DEVICE)

    clip_model.eval()
    blip_model.eval()

    return (
        clip_processor,
        clip_model,
        blip_processor,
        blip_model
    )


# ============================================================
# 4. WATER IMAGE FEATURE EXTRACTION
# ============================================================

def extract_water_features(image):

    rgb_image = np.array(image.convert("RGB"))

    gray_image = cv2.cvtColor(
        rgb_image,
        cv2.COLOR_RGB2GRAY
    )

    hsv_image = cv2.cvtColor(
        rgb_image,
        cv2.COLOR_RGB2HSV
    )

    brightness = float(np.mean(gray_image))
    contrast = float(np.std(gray_image))

    saturation = float(
        np.mean(hsv_image[:, :, 1])
    )

    sharpness = float(
        cv2.Laplacian(
            gray_image,
            cv2.CV_64F
        ).var()
    )

    average_red = float(
        np.mean(rgb_image[:, :, 0])
    )

    average_green = float(
        np.mean(rgb_image[:, :, 1])
    )

    average_blue = float(
        np.mean(rgb_image[:, :, 2])
    )

    return {
        "brightness": brightness,
        "contrast": contrast,
        "saturation": saturation,
        "sharpness": sharpness,
        "average_red": average_red,
        "average_green": average_green,
        "average_blue": average_blue
    }


# ============================================================
# 5. NORMALIZATION
# ============================================================

def normalize(value, minimum, maximum):

    if maximum == minimum:
        return 0.0

    result = (
        (value - minimum) /
        (maximum - minimum)
    ) * 100

    return max(0.0, min(100.0, result))


# ============================================================
# 6. VISUAL POLLUTION SCORE
# ============================================================

def calculate_visual_pollution_score(features):

    brightness = features["brightness"]
    contrast = features["contrast"]
    saturation = features["saturation"]
    sharpness = features["sharpness"]

    low_contrast_score = 100 - normalize(
        contrast, 10, 80
    )

    unusual_color_score = normalize(
        saturation, 40, 220
    )

    low_sharpness_score = 100 - normalize(
        sharpness, 15, 1200
    )

    brightness_penalty = 0

    if brightness < 30 or brightness > 235:
        brightness_penalty = 10

    score = (
        low_contrast_score * 0.35
        + unusual_color_score * 0.30
        + low_sharpness_score * 0.30
        + brightness_penalty * 0.05
    )

    return round(
        max(0, min(100, score)),
        2
    )


# ============================================================
# 7. CLIP IMAGE CLASSIFICATION
# ============================================================

def classify_water_image(
    image,
    clip_processor,
    clip_model
):

    labels = [
        "clear clean water",
        "polluted water",
        "muddy water",
        "dirty water",
        "oily water",
        "water with plastic waste",
        "water with algae",
        "water with garbage",
        "cloudy water",
        "a clean river or lake"
    ]

    inputs = clip_processor(
        text=labels,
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

        probabilities = torch.softmax(
            outputs.logits_per_image,
            dim=1
        )[0]

    results = []

    for label, probability in zip(
        labels,
        probabilities
    ):

        results.append({
            "label": label,
            "score": float(probability.item())
        })

    results.sort(
        key=lambda item: item["score"],
        reverse=True
    )

    return results


# ============================================================
# 8. BLIP IMAGE DESCRIPTION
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
# 9. COMBINE AI ANALYSIS
# ============================================================

def analyze_water_image(
    image,
    clip_processor,
    clip_model,
    blip_processor,
    blip_model
):

    results = classify_water_image(
        image,
        clip_processor,
        clip_model
    )

    caption = generate_image_caption(
        image,
        blip_processor,
        blip_model
    )

    top_result = results[0]

    top_label = top_result["label"]

    top_confidence = round(
        top_result["score"] * 100,
        2
    )

    pollution_labels = [
        "polluted water",
        "muddy water",
        "dirty water",
        "oily water",
        "water with plastic waste",
        "water with algae",
        "water with garbage",
        "cloudy water"
    ]

    pollution_similarity = sum(
        result["score"]
        for result in results
        if result["label"] in pollution_labels
    )

    pollution_similarity = round(
        pollution_similarity * 100,
        2
    )

    return {
        "results": results,
        "caption": caption,
        "top_label": top_label,
        "top_confidence": top_confidence,
        "ai_pollution_confidence": pollution_similarity
    }


# ============================================================
# 10. FINAL CLASSIFICATION
# ============================================================

def calculate_final_result(
    visual_score,
    ai_pollution_confidence
):

    combined_score = (
        visual_score * 0.55
        + ai_pollution_confidence * 0.45
    )

    combined_score = round(
        max(0, min(100, combined_score)),
        2
    )

    if combined_score >= 55:

        classification = "Possible Polluted Water"

        recommendation = (
            "The image shows visual characteristics that may "
            "be associated with muddy water, algae, oil, garbage, "
            "or reduced water clarity. Further water-quality "
            "testing is recommended."
        )

    else:

        classification = "Clean / Non-Polluted Water Appearance"

        recommendation = (
            "The water appears visually clear in this image. "
            "This does not prove that the water is safe to drink "
            "or chemically pollution-free."
        )

    return {
        "classification": classification,
        "combined_score": combined_score,
        "recommendation": recommendation
    }


# ============================================================
# 11. GENERATE ANALYSIS REPORT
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
# 💧 Occaran Trace - Water Analysis Report

## 1. Analysis Details

- Date and time: {timestamp}
- Image filename: {filename}
- Final classification: {final_result["classification"]}
- Combined pollution score: {final_result["combined_score"]}/100

## 2. Visual Image Features

| Feature | Value |
|---|---:|
| Brightness | {features["brightness"]:.2f} |
| Contrast | {features["contrast"]:.2f} |
| Saturation | {features["saturation"]:.2f} |
| Sharpness | {features["sharpness"]:.2f} |
| Average red | {features["average_red"]:.2f} |
| Average green | {features["average_green"]:.2f} |
| Average blue | {features["average_blue"]:.2f} |
| Visual pollution score | {visual_score:.2f}/100 |

## 3. Hugging Face Analysis

- Top AI label: {ai_analysis["top_label"]}
- Top-label similarity: {ai_analysis["top_confidence"]:.2f}%
- AI pollution similarity: {ai_analysis["ai_pollution_confidence"]:.2f}%
- BLIP image description: {ai_analysis["caption"]}

## 4. Interpretation

{final_result["recommendation"]}

## 5. Detailed Classification Scores

| Water Image Category | Similarity (%) |
|---|---:|
"""

    for result in ai_analysis["results"]:

        report += (
            f'| {result["label"]} | '
            f'{result["score"] * 100:.2f} |\\n'
        )

    report += """

## 6. Models Used

- CLIP: openai/clip-vit-base-patch32
- BLIP: Salesforce/blip-image-captioning-base
- OpenCV image processing
- Streamlit dashboard

## 7. Limitations

This application performs experimental visual image analysis.

It cannot directly measure:

- pH
- Turbidity in NTU
- Dissolved oxygen
- Heavy metals
- Bacteria
- Chemical oxygen demand
- Biological oxygen demand
- Oil concentration
- Industrial chemicals

CLIP similarity scores are not verified pollution probabilities.

For reliable water-quality assessment, laboratory testing
and approved environmental sensors are required.
"""

    return report


# ============================================================
# 12. DASHBOARD HEADER
# ============================================================

st.markdown(
    '<div class="title">💧 Occaran Trace</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'AI-Based Water Pollution Image Analysis'
    '</div>',
    unsafe_allow_html=True
)

st.markdown("""
<div class="disclaimer">
<strong>Important:</strong>
This application analyzes visible water characteristics.
It is not an official water-quality testing system.
</div>
""", unsafe_allow_html=True)


# ============================================================
# 13. IMAGE UPLOAD
# ============================================================

st.subheader("Upload Water Image")

uploaded_file = st.file_uploader(
    "Choose a water image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is None:

    st.info("Upload a water image to start the analysis.")

    st.stop()


# ============================================================
# 14. IMAGE PROCESSING
# ============================================================

try:

    image = Image.open(
        uploaded_file
    ).convert("RGB")

    with st.spinner(
        "Loading Hugging Face CLIP and BLIP models..."
    ):

        (
            clip_processor,
            clip_model,
            blip_processor,
            blip_model
        ) = load_models()

    with st.spinner("Analyzing water image..."):

        features = extract_water_features(image)

        visual_score = calculate_visual_pollution_score(
            features
        )

        ai_analysis = analyze_water_image(
            image,
            clip_processor,
            clip_model,
            blip_processor,
            blip_model
        )

        final_result = calculate_final_result(
            visual_score,
            ai_analysis["ai_pollution_confidence"]
        )

except Exception as error:

    st.error(f"Image analysis failed: {error}")

    st.exception(error)

    st.stop()


# ============================================================
# 15. DISPLAY IMAGE AND RESULT
# ============================================================

image_column, result_column = st.columns([1.1, 1])

with image_column:

    st.subheader("Uploaded Water Image")

    st.image(
        image,
        caption=uploaded_file.name,
        use_container_width=True
    )

with result_column:

    st.subheader("Final Analysis")

    if final_result["classification"].startswith("Clean"):

        st.markdown(
            f"""
            <div class="clean-result">
            ✅ {final_result["classification"]}<br>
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
            <div class="polluted-result">
            ⚠️ {final_result["classification"]}<br>
            <small>
            Combined Score:
            {final_result["combined_score"]}/100
            </small>
            </div>
            """,
            unsafe_allow_html=True
        )

    st.write(final_result["recommendation"])


st.divider()


# ============================================================
# 16. VISUAL IMAGE METRICS
# ============================================================

st.subheader("Visual Image Metrics")

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric(
        "Brightness",
        f"{features['brightness']:.2f}"
    )

with col2:
    st.metric(
        "Contrast",
        f"{features['contrast']:.2f}"
    )

with col3:
    st.metric(
        "Saturation",
        f"{features['saturation']:.2f}"
    )

with col4:
    st.metric(
        "Sharpness",
        f"{features['sharpness']:.2f}"
    )


st.divider()


# ============================================================
# 17. AI ANALYSIS
# ============================================================

st.subheader("Hugging Face AI Analysis")

score_column, caption_column = st.columns(2)

with score_column:

    st.metric(
        "Visual Pollution Score",
        f"{visual_score}/100"
    )

    st.metric(
        "CLIP Pollution Similarity",
        f"{ai_analysis['ai_pollution_confidence']:.2f}%"
    )

    st.metric(
        "Combined Analysis Score",
        f"{final_result['combined_score']}/100"
    )

with caption_column:

    st.write("**Top CLIP Classification:**")

    st.info(ai_analysis["top_label"])

    st.write("**BLIP Image Description:**")

    st.info(ai_analysis["caption"])


st.divider()


# ============================================================
# 18. CLASSIFICATION TABLE
# ============================================================

st.subheader("Detailed AI Classification Results")

classification_table = pd.DataFrame([
    {
        "Water Image Category": result["label"],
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
# 19. DOWNLOAD REPORT
# ============================================================

st.subheader("Download Water Analysis Report")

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
    file_name="occaran_trace_water_report.md",
    mime="text/markdown"
)


# ============================================================
# 20. DISCLAIMER
# ============================================================

st.markdown("""
<div class="disclaimer">
<strong>Scientific Limitation:</strong>
Clear-looking water may still contain harmful chemicals or
microorganisms. Visual image analysis cannot confirm water safety.
Laboratory testing is required for reliable water-quality assessment.
</div>
""", unsafe_allow_html=True)





           


 
