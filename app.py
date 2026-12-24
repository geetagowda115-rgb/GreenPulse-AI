
import io
import time
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import torch
import segmentation_models_pytorch as smp
from PIL import Image
from torchvision import transforms

# ---------------------------------------------------------
# GreenPulse AI — deployment application
# Model: U-Net with ResNet34 encoder, 7 LoveDA classes
# ---------------------------------------------------------

st.set_page_config(
    page_title="GreenPulse AI",
    page_icon="🌱",
    layout="wide"
)

CLASS_NAMES = [
    "Background", "Building", "Road", "Water",
    "Barren", "Forest", "Agriculture"
]
NUM_CLASSES = len(CLASS_NAMES)
IMAGE_SIZE = 256
FOREST_CLASS_ID = 5

# RGB palette in model-class order
PALETTE = np.array([
    [80, 80, 80],       # Background
    [220, 50, 50],      # Building
    [245, 140, 35],     # Road
    [40, 130, 230],     # Water
    [205, 180, 90],     # Barren
    [30, 160, 70],      # Forest
    [170, 120, 55],     # Agriculture
], dtype=np.uint8)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_PATH = Path(__file__).parent / "GreenPulse_AI_Model.pth"

IMAGE_TRANSFORM = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH}. "
            "Place GreenPulse_AI_Model.pth beside app.py."
        )

    net = smp.Unet(
        encoder_name="resnet34",
        encoder_weights=None,
        in_channels=3,
        classes=NUM_CLASSES
    )

    try:
        state = torch.load(
            MODEL_PATH, map_location=DEVICE, weights_only=True
        )
    except TypeError:
        state = torch.load(MODEL_PATH, map_location=DEVICE)

    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]

    net.load_state_dict(state)
    net.to(DEVICE)
    net.eval()
    return net


def run_prediction(pil_image, net):
    """Use the same resize and ImageNet normalization as training."""
    rgb_image = pil_image.convert("RGB")
    input_tensor = IMAGE_TRANSFORM(rgb_image).unsqueeze(0).to(DEVICE)

    if DEVICE.type == "cuda":
        torch.cuda.synchronize()
    start = time.perf_counter()

    with torch.inference_mode():
        logits = net(input_tensor)
        pred_small = logits.argmax(dim=1)[0].cpu().numpy()

    if DEVICE.type == "cuda":
        torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - start) * 1000

    # Restore the segmentation map to the uploaded image dimensions.
    pred_image = Image.fromarray(pred_small.astype(np.uint8), mode="L")
    pred_image = pred_image.resize(
        rgb_image.size, resample=Image.Resampling.NEAREST
    )
    pred = np.asarray(pred_image, dtype=np.uint8)

    color_mask = PALETTE[pred]
    overlay = (
        0.55 * np.asarray(rgb_image, dtype=np.float32)
        + 0.45 * color_mask.astype(np.float32)
    ).clip(0, 255).astype(np.uint8)

    return pred, color_mask, overlay, elapsed_ms


def class_percentages(pred):
    counts = np.bincount(pred.reshape(-1), minlength=NUM_CLASSES)
    total = max(int(counts.sum()), 1)
    return counts / total * 100


# ------------------------- UI -------------------------

st.title("🌱 GreenPulse AI")
st.subheader("Intelligent Urban Green Cover and Environmental Monitoring")
st.caption(
    "Deep-learning semantic segmentation of satellite/aerial images "
    "using a U-Net with ResNet34 encoder."
)

with st.sidebar:
    st.header("Project information")
    st.write("**Dataset:** LoveDA")
    st.write("**Task:** Semantic segmentation")
    st.write("**Model:** U-Net + ResNet34")
    st.write("**Classes:** 7 land-cover categories")
    st.write(f"**Runtime device:** {DEVICE.type.upper()}")
    st.divider()
    st.caption(
        "The model was trained on 256×256 inputs with ImageNet "
        "normalization. Upload top-down RGB satellite/aerial imagery."
    )

tab1, tab2, tab3 = st.tabs(
    ["Image Analysis", "Model Evaluation", "About Project"]
)

with tab1:
    st.markdown("### Upload a satellite image")
    uploaded = st.file_uploader(
        "Choose a PNG, JPG or JPEG image",
        type=["png", "jpg", "jpeg"]
    )

    if uploaded is not None:
        image = Image.open(uploaded).convert("RGB")
        st.image(image, caption="Uploaded satellite image", use_container_width=True)

        try:
            with st.spinner("Analysing image with GreenPulse AI..."):
                model = load_model()
                pred, color_mask, overlay, elapsed_ms = run_prediction(image, model)
                percentages = class_percentages(pred)

            forest_share = float(percentages[FOREST_CLASS_ID])
            st.success("Image analysis completed.")

            m1, m2, m3 = st.columns(3)
            m1.metric("Predicted forest cover", f"{forest_share:.2f}%")
            m2.metric("Inference time", f"{elapsed_ms:.1f} ms")
            m3.metric("Image dimensions", f"{image.width} × {image.height}")

            st.markdown("### Segmentation results")
            c1, c2 = st.columns(2)
            with c1:
                st.image(
                    color_mask,
                    caption="Predicted land-cover segmentation",
                    use_container_width=True
                )
            with c2:
                st.image(
                    overlay,
                    caption="Segmentation overlay",
                    use_container_width=True
                )

            st.markdown("### Land-cover distribution")
            distribution = pd.DataFrame({
                "Land-cover class": CLASS_NAMES,
                "Predicted area (%)": percentages
            })
            st.dataframe(
                distribution.style.format({"Predicted area (%)": "{:.2f}%"}),
                use_container_width=True,
                hide_index=True
            )
            st.bar_chart(
                distribution.set_index("Land-cover class")["Predicted area (%)"]
            )

            legend_cols = st.columns(4)
            for i, name in enumerate(CLASS_NAMES):
                color = PALETTE[i]
                hex_color = "#{:02x}{:02x}{:02x}".format(*color)
                legend_cols[i % 4].markdown(
                    f"<span style='display:inline-block;width:12px;height:12px;"
                    f"background:{hex_color};margin-right:6px;'></span>{name}",
                    unsafe_allow_html=True
                )

            mask_bytes = io.BytesIO()
            Image.fromarray(color_mask).save(mask_bytes, format="PNG")
            st.download_button(
                "Download segmentation map",
                data=mask_bytes.getvalue(),
                file_name="greenpulse_segmentation.png",
                mime="image/png"
            )

            st.info(
                "Forest cover is the percentage of pixels predicted as the "
                "LoveDA Forest class. Agriculture is reported separately. "
                "This is an image-based land-cover estimate, not a direct "
                "measurement of air quality, temperature or biodiversity."
            )

        except Exception as exc:
            st.error(f"Analysis failed: {exc}")
    else:
        st.info("Upload a top-down satellite/aerial image to begin analysis.")

with tab2:
    st.markdown("### Previously recorded validation results")
    st.warning(
        "These are results recorded in the original training notebook on "
        "the labelled validation split. They are not live accuracy for "
        "the uploaded image and do not represent a separate test-set score."
    )

    a, b = st.columns(2)
    a.metric("Validation pixel accuracy", "64.95%", help="Recorded at best checkpoint epoch 22.")
    b.metric("Validation mean IoU", "45.67%", help="Best validation mIoU recorded in the notebook.")

    class_results = pd.DataFrame({
        "Class": CLASS_NAMES,
        "IoU (%)": [45.67, 49.50, 48.56, 60.93, 25.23, 35.14, 54.63],
        "F1 (%)": [62.70, 66.22, 65.37, 75.72, 40.30, 52.01, 70.66]
    })
    st.dataframe(
        class_results.style.format({"IoU (%)": "{:.2f}", "F1 (%)": "{:.2f}"}),
        use_container_width=True,
        hide_index=True
    )

    st.markdown("### Current model footprint")
    if MODEL_PATH.exists():
        st.metric("Checkpoint file size", f"{MODEL_PATH.stat().st_size / (1024**2):.2f} MB")
    else:
        st.error("Checkpoint file is missing beside app.py.")

    st.markdown(
        "**Green AI status:** Inference latency is measured for each uploaded "
        "image. Energy and carbon savings have not yet been established by a "
        "controlled baseline-versus-optimized experiment, so no energy-saving "
        "claim is displayed."
    )

with tab3:
    st.markdown("### Project overview")
    st.write(
        "GreenPulse AI analyses high-resolution satellite/aerial imagery "
        "and assigns a land-cover class to each pixel. It produces a "
        "colour-coded segmentation map and estimates the share of pixels "
        "predicted as forest vegetation."
    )
    st.markdown("### Model classes")
    st.table(pd.DataFrame({
        "Class ID": list(range(NUM_CLASSES)),
        "Land-cover category": CLASS_NAMES
    }))
    st.markdown("### Technology stack")
    st.write(
        "- Python and PyTorch\n"
        "- U-Net semantic segmentation\n"
        "- ResNet34 encoder with ImageNet-pretrained initialization during training\n"
        "- LoveDA remote-sensing dataset\n"
        "- Streamlit deployment"
    )
    st.markdown("### Project team")
    st.write(
        "- Team Lead: Poornima N\n"
        "- Team Members: Anusha Mahesh Naik, Geetha B N"
    )

st.divider()
st.caption(
    "GreenPulse AI | Academic project | Results are model predictions "
    "and should be interpreted with the stated validation limitations."
)

