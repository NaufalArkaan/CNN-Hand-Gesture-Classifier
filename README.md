# Hand Gesture Pattern Classification with CNN

This project is a learning-based implementation of a Convolutional Neural Network (CNN)
for classifying hand gesture images into predefined visual patterns.
The model is deployed as a simple web application using Streamlit,
allowing users to upload images or capture gestures via a camera for prediction.

This project focuses on understanding how CNNs learn visual patterns from image data
and how trained models can be deployed for interactive use.

---

## 📌 Project Overview

Hand gestures are a common form of visual interaction.
In this project, a CNN model is trained to recognize **visual gesture patterns**
based on a large image dataset.
The system does **not** interpret or translate the semantic meaning of gestures,
but instead classifies them according to the patterns learned during training.

The application is intended as:
- A learning project for CNN-based image classification
- A demonstration of model deployment using Streamlit
- A foundation for further development in gesture-based interaction systems

---

## 🚀 Features

- Upload hand gesture images for classification
- Capture hand gestures using a webcam
- Confidence-based prediction results
- Lightweight and interactive Streamlit interface
- Easy deployment using Streamlit Community Cloud

---

## 🧠 Model Description

- Model type: Convolutional Neural Network (CNN)
- Input size: 100 × 100 RGB images
- Output: Gesture pattern classes (Pattern A – Pattern J)
- Framework: TensorFlow / Keras
- Task: Image classification based on visual similarity

The model predicts the most likely gesture pattern based on
features extracted from the input image.

---

## 📊 Output Explanation

The application provides:
- **Predicted Gesture Pattern** (e.g., Gesture Pattern A)
- **Confidence Score** indicating model certainty

If the confidence score is below a defined threshold,
the system will return:
> *Gesture pattern not recognized*

This helps reduce unreliable predictions for ambiguous inputs.

---

## ⚠️ Limitations

- The system does not translate or interpret official sign languages
- Predictions depend on similarity to the training dataset
- Performance may vary with lighting, background, and camera quality
- Real-time continuous video recognition is not implemented

These limitations are acknowledged as part of the learning scope of the project.

---

## 🛠️ Tech Stack

- Python
- TensorFlow / Keras
- Streamlit
- NumPy
- Pillow

---

## ▶️ How to Run Locally

1. Install dependencies:
   ```bash
   pip install -r requirements.txt

---

## 🖼️ Demo Output

Below are example outputs from the application demonstrating
hand gesture pattern classification using both image upload
and camera input.

### 📷 Camera Input Example
![Camera Input Demo](assets/demo_camera.png)

### 🖼️ Image Upload Example
![Image Upload Demo](assets/demo_upload.png)

The system displays the predicted gesture pattern along with
a confidence score to indicate the reliability of the prediction.
