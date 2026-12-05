# 🌊 OceanTrace AI

## 📌 Project Overview

OceanTrace AI is a Deep Learning and Generative AI project for underwater image analysis and marine pollution awareness. It combines a CNN image-classification model, BLIP image captioning, and FLAN-T5 text generation to produce preliminary AI-assisted research reports.

The project uses an existing underwater image dataset containing 5,130 images. Images are explored and prepared for model development, then analyzed through image classification, caption generation, report generation, and comparison of two sample images.

**Note:** The current dataset has only one detected class. Therefore, classification results and pollution-related observations should be treated as preliminary and require human verification.

## 🎯 Project Objectives

- **Image Classification:** Train a CNN model to classify underwater images.
- **Image Captioning:** Use BLIP to generate natural-language image descriptions.
- **Research Report Generation:** Use FLAN-T5 to create structured reports from image captions.
- **Pollution Awareness:** Examine possible indicators of marine plastic pollution.
- **Environmental Impact:** Describe potential effects on marine animals and ecosystems.
- **Prevention Suggestions:** Generate practical recommendations for reducing marine pollution.
- **Multiple Image Analysis:** Analyze two images and generate separate reports.
- **Report Comparison:** Compare observations from the generated reports.
- **Visualization:** Present comparison results using charts.
- **AI Integration:** Combine CNN, BLIP, and FLAN-T5 in one workflow.

## 🛠️ Technologies Used

- Python
- TensorFlow / Keras
- CNN (Deep Learning)
- BLIP (Image Captioning)
- FLAN-T5 (Text Generation)
- Pandas, NumPy
- Matplotlib
- Jupyter Notebook

## 🔄 Project Workflow

```text
Underwater Image Dataset (5,130 images)
                 |
                 v
       Data Loading & Exploration
                 |
                 v
       Image Preprocessing (224x224)
                 |
                 v
       Dataset Split & Label Encoding
                 |
                 v
          CNN Model Training
                 |
                 v
           CNN Evaluation
                 |
                 v
        Select Two Underwater Images
                 |
                 v
        BLIP Image Captioning
                 |
                 v
       FLAN-T5 Report Generation
                 |
                 v
        Compare Both AI Reports
                 |
                 v
       Visualize Comparison Results
                 |
                 v
   Marine Pollution Research Assistance
```

## 📁 Repository Structure

```text
OceanTrace-AI/
├── README.md
├── notebooks/
│   └── OceanTrace_AI_An_Intelligent_Marine_Plastic_Pollution_Detection_and_Research_Assistant_(1).ipynb
└── assets/
    └── OceanTrace AI Marine Pollution Workflow (3).png
```

## 📂 Project Files

- **Notebook:** [Open the project notebook](notebooks/OceanTrace_AI_An_Intelligent_Marine_Plastic_Pollution_Detection_and_Research_Assistant_(1).ipynb)
- **Workflow Diagram:** [View the project workflow](assets/OceanTrace%20AI%20Marine%20Pollution%20Workflow%20(3).png)

## ⚠️ Important Note

AI-generated captions and reports provide preliminary observations, not confirmed pollution detection. Outputs must be reviewed by a human, and the current single-class dataset limits reliable multi-class classification.
