
import os
import streamlit as st
import numpy as np
import torch
import segmentation_models_pytorch as smp
import matplotlib.pyplot as plt

from PIL import Image

# -------------------------------
# PAGE CONFIGURATION
# -------------------------------

st.set_page_config(
    page_title="GreenPulse AI",
    page_icon="🌱",
    layout="wide"
)

# -------------------------------
# MODEL CONFIGURATION
# -------------------------------

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

MODEL_PATH = os.path.join(
    os.path.dirname(__file__),
    "GreenPulse_AI_Model.pth"
)

@st.cache_resource
def load_model():

    model = smp.Unet(
        encoder_name="resnet34",
        encoder_weights=None,
        in_channels=3,
        classes=7
    )

    state_dict = torch.load(
        MODEL_PATH,
        map_location=DEVICE,
        weights_only=True
    )

    model.load_state_dict(state_dict)
    model.to(DEVICE)
    model.eval()

    return model

model = load_model()

# -------------------------------
# CLASS INFORMATION
# -------------------------------

CLASS_NAMES = [
    "Background",
    "Building",
    "Road",
    "Water",
    "Barren",
    "Forest",
    "Agriculture"
]

COLORS = np.array([
    [0, 0, 0],
    [255, 0, 0],
    [255, 255, 0],
    [0, 0, 255],
    [139, 69, 19],
    [0, 255, 0],
    [255, 165, 0]
], dtype=np.uint8)

# -------------------------------
# SIDEBAR NAVIGATION
# -------------------------------

st.sidebar.title("🌱 GreenPulse AI")

page = st.sidebar.radio(
    "Navigation",
    ["Dashboard", "Image Analysis", "About Project"]
)

# -------------------------------
# DASHBOARD
# -------------------------------

if page == "Dashboard":

    st.title("🌱 GreenPulse AI")
    st.subheader(
        "Intelligent Urban Green Cover and Environmental Health Monitoring"
    )

    st.write(
        "GreenPulse AI uses deep learning and satellite imagery "
        "to identify land-cover categories and monitor urban green spaces."
    )

    st.markdown("### Project Overview")

    col1, col2, col3 = st.columns(3)

    col1.metric("Deep Learning", "U-Net")
    col2.metric("Encoder", "ResNet34")
    col3.metric("Classes", "7")

    st.markdown("### Land Cover Categories")

    for name in CLASS_NAMES:
        st.write("🌍 " + name)

# -------------------------------
# IMAGE ANALYSIS
# -------------------------------

elif page == "Image Analysis":

    st.title("🛰️ Satellite Image Analysis")

    uploaded = st.file_uploader(
        "Upload a satellite image",
        type=["png", "jpg", "jpeg"]
    )

    if uploaded:

        image = Image.open(uploaded).convert("RGB")

        st.subheader("Uploaded Satellite Image")

        st.image(
            image,
            use_container_width=True
        )

        # Prepare image for model
        resized_image = image.resize((256, 256))

        image_array = (
            np.array(resized_image).astype(np.float32) / 255.0
        )

        input_tensor = torch.tensor(
            image_array,
            dtype=torch.float32
        ).permute(2, 0, 1).unsqueeze(0)

        input_tensor = input_tensor.to(DEVICE)

        # Generate AI prediction
        with torch.no_grad():

            output = model(input_tensor)

            prediction = torch.argmax(
                output,
                dim=1
            )

            prediction = prediction.squeeze(0).cpu().numpy()

        st.success("AI prediction completed!")

        # Convert prediction into coloured map
        colored_prediction = COLORS[prediction]

        # Display ground truth and prediction
        st.subheader("Segmentation Results")

        col1, col2 = st.columns(2)

        mask_path = os.path.join(
            os.path.dirname(__file__),
            "1366_mask.png"
        )

        with col1:

            st.markdown("**Ground Truth**")

            if os.path.exists(mask_path):

                ground_truth = Image.open(mask_path)

                ground_truth = ground_truth.resize(
                    (256, 256),
                    Image.Resampling.NEAREST
                )

                st.image(
                    np.array(ground_truth),
                    caption="Actual Ground Truth Mask",
                    use_container_width=True
                )

            else:

                st.info("Ground truth mask is not available.")

        with col2:

            st.markdown("**GreenPulse AI Prediction**")

            st.image(
                colored_prediction,
                caption="AI Segmentation Result",
                use_container_width=True
            )

        # Class legend
        st.subheader("Land Cover Legend")

        for i, name in enumerate(CLASS_NAMES):

            color = COLORS[i]

            st.markdown(
                f'<span style="display:inline-block;'
                f'width:15px;height:15px;'
                f'background-color:rgb({color[0]},{color[1]},{color[2]});'
                f'margin-right:10px;"></span>{name}',
                unsafe_allow_html=True
            )

# -------------------------------
# ABOUT PROJECT
# -------------------------------

elif page == "About Project":

    st.title("About GreenPulse AI")

    st.write(
        "GreenPulse AI is a deep-learning-based satellite image "
        "segmentation project designed to identify different "
        "land-cover categories."
    )

    st.subheader("Technology Stack")

    st.write("""
    - Python
    - PyTorch
    - U-Net Architecture
    - ResNet34 Encoder
    - LoveDA Dataset
    - Streamlit
    - NumPy
    - Matplotlib
    """)

    st.subheader("Model Information")

    st.write("""
    The model performs semantic segmentation and identifies
    seven land-cover classes:

    1. Background
    2. Building
    3. Road
    4. Water
    5. Barren
    6. Forest
    7. Agriculture
    """)
