
import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms
from PIL import Image
import numpy as np
import os

# ====================================================================
# MODEL DEFINITION (Same as training)
# ====================================================================

class FinetuneModel(nn.Module):
    def __init__(self, backbone, num_classes=7, dropout_rate=0.3):
        super(FinetuneModel, self).__init__()
        self.backbone = backbone
        self.head = nn.Sequential(
            nn.Dropout(dropout_rate),
            nn.Linear(2048, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        x = self.backbone(x)
        x = self.head(x)
        return x

# ====================================================================
# LOAD MODEL
# ====================================================================

@st.cache_resource
def load_model():
    """Load the trained model"""
    device = torch.device('cuda' if torch.cuda.is_available() else 
                         'mps' if torch.backends.mps.is_available() else 'cpu')

    # Create model architecture
    backbone = models.resnet50(pretrained=False)
    backbone.fc = nn.Identity()
    model = FinetuneModel(backbone, num_classes=7, dropout_rate=0.3).to(device)

    # Load checkpoint
    checkpoint_path = 'checkpoints/best_finetuned_model.pth'

    if not os.path.exists(checkpoint_path):
        st.error(f"Model not found at {checkpoint_path}. Please train the model first!")
        return None, None, device

    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    class_names = checkpoint['class_names']

    return model, class_names, device

# ====================================================================
# PREPROCESSING
# ====================================================================

def preprocess_image(image):
    """Preprocess uploaded image"""
    transform = transforms.Compose([
        transforms.Resize((100, 100)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    return transform(image)

# ====================================================================
# PREDICTION
# ====================================================================

def predict(image, model, class_names, device):
    """Make prediction on image"""
    image_tensor = preprocess_image(image).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(image_tensor)
        probabilities = F.softmax(outputs, dim=1)
        confidence, predicted_idx = torch.max(probabilities, 1)

    predicted_class = class_names[predicted_idx.item()]
    confidence_score = confidence.item()

    all_probs = {class_names[i]: probabilities[0][i].item() 
                 for i in range(len(class_names))}

    return predicted_class, confidence_score, all_probs

# ====================================================================
# CLASS INFORMATION
# ====================================================================

CLASS_INFO = {
    'nv': {
        'name': 'Melanocytic Nevi',
        'description': 'Benign moles (non-cancerous)',
        'risk': 'LOW',
        'color': '#4ECDC4',
        'emoji': '✅'
    },
    'mel': {
        'name': 'Melanoma',
        'description': 'Malignant skin cancer - DANGEROUS!',
        'risk': 'HIGH',
        'color': '#FF6B6B',
        'emoji': '🚨'
    },
    'bkl': {
        'name': 'Benign Keratosis',
        'description': 'Seborrheic keratoses (harmless)',
        'risk': 'LOW',
        'color': '#45B7D1',
        'emoji': '✅'
    },
    'bcc': {
        'name': 'Basal Cell Carcinoma',
        'description': 'Common skin cancer (treatable)',
        'risk': 'MEDIUM',
        'color': '#FFA07A',
        'emoji': '⚠️'
    },
    'akiec': {
        'name': 'Actinic Keratoses',
        'description': 'Precancerous lesions (monitor closely)',
        'risk': 'MEDIUM',
        'color': '#98D8C8',
        'emoji': '⚠️'
    },
    'vasc': {
        'name': 'Vascular Lesions',
        'description': 'Blood vessel lesions (usually benign)',
        'risk': 'LOW',
        'color': '#F7DC6F',
        'emoji': '✅'
    },
    'df': {
        'name': 'Dermatofibroma',
        'description': 'Benign fibrous tissue growth (harmless)',
        'risk': 'LOW',
        'color': '#BB8FCE',
        'emoji': '✅'
    }
}

# ====================================================================
# STREAMLIT APP
# ====================================================================

def main():
    st.set_page_config(
        page_title="Skin Lesion Classifier",
        page_icon="🔬",
        layout="wide"
    )

    # Header
    st.title("🔬 Skin Lesion Classification System")
    st.markdown("### AI-Powered Dermoscopic Image Analysis")
    st.markdown("---")

    # Sidebar
    st.sidebar.header("ℹ️ About")
    st.sidebar.info(
        "This application uses a deep learning model trained on the HAM10000 dataset "
        "to classify skin lesions into 7 categories. Upload a dermoscopic image to get started."
    )

    st.sidebar.header("📋 Lesion Types")
    for code, info in CLASS_INFO.items():
        st.sidebar.markdown(f"**{info['emoji']} {code.upper()}**: {info['name']}")

    st.sidebar.markdown("---")
    st.sidebar.warning(
        "⚠️ **Disclaimer**: This tool is for educational purposes only. "
        "Always consult a medical professional for diagnosis."
    )

    # Load model
    model, class_names, device = load_model()

    if model is None:
        st.stop()

    st.success(f"✅ Model loaded successfully! Running on: **{device}**")

    # File uploader
    st.markdown("## 📤 Upload Image")
    uploaded_file = st.file_uploader(
        "Choose a dermoscopic image...",
        type=['jpg', 'jpeg', 'png'],
        help="Upload a clear dermoscopic image of the skin lesion"
    )

    if uploaded_file is not None:
        # Display uploaded image
        image = Image.open(uploaded_file).convert('RGB')

        col1, col2 = st.columns([1, 1])

        with col1:
            st.markdown("### 🖼️ Uploaded Image")
            st.image(image, use_column_width=True)

        # Make prediction
        with st.spinner("🔄 Analyzing image..."):
            predicted_class, confidence, all_probs = predict(image, model, class_names, device)

        with col2:
            st.markdown("### 🎯 Prediction Results")

            info = CLASS_INFO[predicted_class]

            # Main prediction box
            if info['risk'] == 'HIGH':
                st.error(f"### {info['emoji']} {predicted_class.upper()}: {info['name']}")
            elif info['risk'] == 'MEDIUM':
                st.warning(f"### {info['emoji']} {predicted_class.upper()}: {info['name']}")
            else:
                st.success(f"### {info['emoji']} {predicted_class.upper()}: {info['name']}")

            st.markdown(f"**Description:** {info['description']}")
            st.markdown(f"**Confidence:** `{confidence*100:.2f}%`")
            st.markdown(f"**Risk Level:** `{info['risk']}`")

            # Warning for melanoma
            if predicted_class == 'mel' and confidence > 0.5:
                st.markdown("---")
                st.error(
                    "🚨 **HIGH MELANOMA RISK DETECTED!**\n\n"
                    "Please consult a dermatologist immediately for professional evaluation."
                )

        # Probability distribution
        st.markdown("---")
        st.markdown("### 📊 Probability Distribution")

        # Sort probabilities
        sorted_probs = sorted(all_probs.items(), key=lambda x: x[1], reverse=True)

        for class_name, prob in sorted_probs:
            info = CLASS_INFO[class_name]
            col1, col2, col3 = st.columns([1, 4, 1])

            with col1:
                st.markdown(f"**{class_name.upper()}**")
            with col2:
                st.progress(prob)
            with col3:
                st.markdown(f"`{prob*100:.2f}%`")

        # Detailed results table
        st.markdown("---")
        st.markdown("### 📋 Detailed Analysis")

        results_data = []
        for class_name, prob in sorted_probs:
            info = CLASS_INFO[class_name]
            results_data.append({
                'Class': class_name.upper(),
                'Name': info['name'],
                'Probability': f"{prob*100:.2f}%",
                'Risk Level': info['risk'],
                'Description': info['description']
            })

        st.table(results_data)

    else:
        # Show sample images info
        st.markdown("### 👆 Upload an image to get started!")
        st.markdown(
            "**Supported formats:** JPG, JPEG, PNG\n\n"
            "**Best results with:** High-quality dermoscopic images"
        )

if __name__ == "__main__":
    main()
