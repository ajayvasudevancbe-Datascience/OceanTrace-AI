# 🌊 Ocean Trace – AI-Powered Water Pollution Detection

### 📌 Project Overview

Developed an AI-powered water image analysis application using **Python, Streamlit, CLIP and BLIP** to examine uploaded water images and identify visual similarities with different water conditions.

The application extracts image properties, generates an AI image description, compares water-category similarities and creates a downloadable analysis report.

### 🔗 Live Application

🚀 **Streamlit App:** [Open Ocean Trace](https://oceantrace-ai-bfn4w8ezqfsdafjir6keod.streamlit.app/)

> Replace `YOUR_STREAMLIT_APP_URL` with the public URL assigned to your deployed Streamlit application.

### 🛠️ Technologies Used

- 🐍 Python
- 🌐 Streamlit
- 🤖 CLIP (`openai/clip-vit-base-patch32`)
- 📝 BLIP Image Captioning (`Salesforce/blip-image-captioning-base`)
- 👁️ OpenCV
- 🖼️ Pillow (PIL)
- 📊 Pandas
- 🔢 NumPy
- 🔥 PyTorch
- 🤗 Hugging Face Transformers

### ⚙️ Key Features

- 🖼️ Upload water images in JPG, JPEG and PNG formats.
- 🤖 Compare uploaded images with water-condition categories using CLIP.
- 📝 Generate image descriptions using BLIP.
- 📊 Extract brightness, contrast, saturation and sharpness.
- 🌊 Display similarity scores for multiple water categories.
- 📈 Calculate an experimental combined visual analysis score.
- 📄 Generate and download a water image analysis report.
- 🎨 Streamlit dashboard with ocean blue, dark blue and purple styling.

### 🔍 AI Analysis Categories

- Clear clean water
- Polluted water
- Muddy water
- Dirty water
- Oily water
- Water with plastic waste
- Water with algae
- Water with garbage
- Cloudy water
- Clean river or lake

### 📈 Analysis Approach

The application combines two experimental signals:

1. **Visual feature score:** OpenCV extracts image properties such as brightness, contrast, saturation and sharpness. A rule-based heuristic calculates a visual score.
2. **CLIP category similarity:** CLIP compares the uploaded image with predefined water-condition text labels.
3. **Combined score:** The current implementation combines the heuristic visual score (55%) and CLIP pollution-category similarity (45%).

BLIP generates a natural-language description of the uploaded image.

**Important:** These scores are experimental image-analysis outputs. They are not scientifically validated pollution probabilities or laboratory measurements.

### ⭐ Key Findings

- CLIP provides relative visual similarity scores across the selected categories.
- BLIP generates a description based on the uploaded image.
- OpenCV provides measurable image properties for additional inspection.
- The report combines the AI outputs and image properties for review.
- Image appearance alone cannot establish whether water is safe or contaminated.

### 🚀 Future Improvements

- Train and evaluate a dedicated water-pollution classification model using labelled images.
- Improve plastic waste, floating garbage and oil-like surface detection.
- Evaluate the model on a separate labelled test dataset.
- Integrate water-quality sensor readings such as pH, turbidity and dissolved oxygen.
- Add location-based environmental monitoring.
- Improve dashboard analytics and report visualizations.

### ⚠️ Limitations

- CLIP similarity scores are not calibrated probabilities.
- The visual feature score is a heuristic and is not a validated pollution measurement.
- Natural sediment, algae, lighting and reflections can affect image appearance.
- The application cannot directly measure pH, turbidity, dissolved oxygen, bacteria, heavy metals, COD, BOD or chemical contamination.
- Clear-looking water may still contain harmful contaminants.
- Laboratory testing and approved sensors are required to confirm actual water quality.

### ▶️ Run Locally

Use Python 3.10 or 3.11, create a virtual environment, and install the dependencies:

```bash
pip install -r requirements.txt
streamlit run app.py
```

The first run downloads the CLIP and BLIP model weights from Hugging Face. CPU inference may be slow; a compatible GPU can improve performance.

### 🤖 Pretrained Models

- [CLIP – openai/clip-vit-base-patch32](https://huggingface.co/openai/clip-vit-base-patch32)
- [BLIP – Salesforce/blip-image-captioning-base](https://huggingface.co/Salesforce/blip-image-captioning-base)

---

**Ocean Trace** | AI-Powered Water Image Analysis
