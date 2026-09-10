import torch
import pickle
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms, models
from PIL import Image

import streamlit as st
import pandas as pd
import plotly.express as px


# 
# 1. Configuration (edit these if your files/needs change)
# 
MODEL_PATH = "classification_model.pth"
ENCODER_PATH = "label_encoder.pkl"
ARCH = "resnet18"        # "resnet18", "resnet34", or "resnet50"
IMG_SIZE = 224
NORM_MEAN = [0.485, 0.456, 0.406]
NORM_STD = [0.229, 0.224, 0.225]
TOP_K = 5
SHOW_PROB_CHART = True
CONF_THRESHOLD = 0.7
MAX_BATCH = 64

# Auto-select device (GPU if available, else CPU)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# 
# 2. Page config
# 
st.set_page_config(
    page_title="Image Classifier",
    page_icon="",   # no icon
    layout="wide",
)


# 
# 3. Helpers (cached)
# 
@st.cache_resource
def load_label_encoder(path: str):
    with open(path, "rb") as f:
        return pickle.load(f)


@st.cache_resource
def build_model(arch: str, num_classes: int):
    ctor = {
        "resnet18": models.resnet18,
        "resnet34": models.resnet34,
        "resnet50": models.resnet50,
    }[arch]
    model = ctor(weights=None)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


@st.cache_resource
def load_model(model_path: str, arch: str, num_classes: int, device: str):
    model = build_model(arch, num_classes)
    ckpt = torch.load(model_path, map_location=device, weights_only=False)
    state = ckpt.get("model_state", ckpt)
    model.load_state_dict(state)
    model.eval()
    model.to(device)
    return model


def get_eval_transform():
    return transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(NORM_MEAN, NORM_STD),
    ])


@torch.no_grad()
def predict(image: Image.Image, model, transform, device, class_names):
    """Return (probs_np, predicted_idx) for a single PIL image."""
    if image.mode != "RGB":
        image = image.convert("RGB")
    x = transform(image).unsqueeze(0).to(device)
    logits = model(x)
    probs = F.softmax(logits, dim=1).cpu().numpy()[0]
    return probs, int(probs.argmax())


@torch.no_grad()
def predict_batch(images, model, transform, device, batch_size=32):
    """Predict a list of PIL images; returns list of (probs, idx)."""
    results = []
    for i in range(0, len(images), batch_size):
        chunk = images[i:i + batch_size]
        tensors = []
        for im in chunk:
            if im.mode != "RGB":
                im = im.convert("RGB")
            tensors.append(transform(im))
        batch = torch.stack(tensors).to(device)
        logits = model(batch)
        probs = F.softmax(logits, dim=1).cpu().numpy()
        for p in probs:
            results.append((p, int(p.argmax())))
    return results


# 
# 4. Load model & encoder 
# 
if not Path(MODEL_PATH).exists():
    st.error(f"Model file not found: `{MODEL_PATH}`")
    st.info("Place your `classification_model.pth` in this directory or update MODEL_PATH.")
    st.stop()

if not Path(ENCODER_PATH).exists():
    st.error(f"Encoder file not found: `{ENCODER_PATH}`")
    st.stop()

try:
    label_encoder = load_label_encoder(ENCODER_PATH)
    class_names = list(label_encoder.classes_)
    num_classes = len(class_names)
except Exception as e:
    st.error(f"Failed to load label encoder: {e}")
    st.stop()

try:
    model = load_model(MODEL_PATH, ARCH, num_classes, DEVICE)
except Exception as e:
    st.error(f"Failed to load model: {e}")
    st.info("Check that the `ARCH` constant matches your checkpoint architecture.")
    st.stop()

transform = get_eval_transform()



# 
# 5. Main UI – two tabs
# 
st.title("Image Classification")
st.markdown("Upload one or many images to get predictions.")

tab1, tab2 = st.tabs(["Single Image", "Batch"])


#  TAB 1: SINGLE IMAGE =
with tab1:
    uploaded = st.file_uploader(
        "Upload an image", type=["png", "jpg", "jpeg", "webp", "bmp"],
        key="single"
    )

    if uploaded is not None:
        try:
            img = Image.open(uploaded)
        except Exception as e:
            st.error(f"Cannot open image: {e}")
            st.stop()

        col1, col2 = st.columns([1, 1])

        with col1:
            st.image(img, caption="Input image", use_container_width=True)

        with col2:
            probs, pred_idx = predict(img, model, transform, DEVICE, class_names)
            pred_name = class_names[pred_idx]
            confidence = float(probs[pred_idx])

            # Result card
            color = "green" if confidence >= CONF_THRESHOLD else "orange"
            st.markdown(
                f"""
                <div style="border:2px solid {color}; border-radius:12px;
                            padding:16px; text-align:center;">
                    <div style="font-size:14px; color:#666;">Predicted class</div>
                    <div style="font-size:28px; font-weight:700; color:{color};">
                        {pred_name}
                    </div>
                    <div style="font-size:18px; margin-top:8px;">
                        Confidence: <b>{confidence*100:.2f}%</b>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            # Top-K table
            top_idx = np.argsort(probs)[::-1][:TOP_K]
            rows = []
            for i in top_idx:
                rows.append({
                    "Class": class_names[i],
                    "Probability": float(probs[i]),
                    "%": f"{probs[i]*100:.2f}%",
                })
            st.markdown(f"#### Top-{TOP_K} predictions")
            st.dataframe(pd.DataFrame(rows), use_container_width=True,
                         hide_index=True)

            # Probability chart
            if SHOW_PROB_CHART:
                chart_data = pd.DataFrame({
                    "Class": [class_names[i] for i in top_idx],
                    "Probability": [probs[i] for i in top_idx],
                })
                fig = px.bar(chart_data, x="Probability", y="Class",
                             orientation="h",
                             color="Probability",
                             color_continuous_scale="Viridis",
                             height=max(300, 25 * len(chart_data)))
                fig.update_layout(yaxis=dict(autorange="reversed"),
                                  showlegend=False)
                st.plotly_chart(fig, use_container_width=True)

            # Download single result CSV
            res_df = pd.DataFrame([{
                "filename": uploaded.name,
                "predicted_class": pred_name,
                "confidence": confidence,
                **{f"p_{class_names[i]}": float(probs[i])
                   for i in range(num_classes)},
            }])
            csv_bytes = res_df.to_csv(index=False).encode("utf-8")
            st.download_button("Download result (CSV)",
                               csv_bytes,
                               file_name="prediction.csv",
                               mime="text/csv")


#  TAB 2: BATCH 
with tab2:
    st.caption(f"Upload up to {MAX_BATCH} images at once.")
    files = st.file_uploader(
        "Upload multiple images",
        type=["png", "jpg", "jpeg", "webp", "bmp"],
        accept_multiple_files=True,
        key="batch",
    )

    if files:
        if len(files) > MAX_BATCH:
            st.warning(f"Too many files – only the first {MAX_BATCH} will be used.")
            files = files[:MAX_BATCH]

        images = []
        names = []
        for f in files:
            try:
                images.append(Image.open(f))
                names.append(f.name)
            except Exception as e:
                st.error(f"Failed to open {f.name}: {e}")

        if images:
            with st.spinner(f"Running inference on {len(images)} images..."):
                results = predict_batch(images, model, transform, DEVICE,
                                        batch_size=32)

            # Results table
            rows = []
            for name, (probs, idx) in zip(names, results):
                rows.append({
                    "filename": name,
                    "predicted_class": class_names[idx],
                    "confidence": float(probs[idx]),
                })
            df = pd.DataFrame(rows)
            st.dataframe(df, use_container_width=True, hide_index=True)

            # Summary stats
            st.markdown("#### Summary")
            col_a, col_b, col_c = st.columns(3)
            col_a.metric("Images", len(images))
            col_b.metric("Unique classes predicted",
                         df["predicted_class"].nunique())
            col_c.metric("Avg confidence",
                         f"{df['confidence'].mean()*100:.2f}%")

            # Class distribution chart
            counts = df["predicted_class"].value_counts().reset_index()
            counts.columns = ["Class", "Count"]
            fig = px.bar(counts, x="Class", y="Count",
                         color="Count", color_continuous_scale="Tealgrn")
            st.plotly_chart(fig, use_container_width=True)

            # Download full CSV with all probabilities
            full_rows = []
            for name, (probs, idx) in zip(names, results):
                row = {
                    "filename": name,
                    "predicted_class": class_names[idx],
                    "confidence": float(probs[idx]),
                }
                for i in range(num_classes):
                    row[f"p_{class_names[i]}"] = float(probs[i])
                full_rows.append(row)
            full_df = pd.DataFrame(full_rows)
            csv_bytes = full_df.to_csv(index=False).encode("utf-8")
            st.download_button("Download all predictions (CSV)",
                               csv_bytes,
                               file_name="batch_predictions.csv",
                               mime="text/csv")

            # Thumbnail gallery (collapsed)
            with st.expander("Thumbnail gallery", expanded=False):
                cols = st.columns(4)
                for i, (img, name, (_, idx)) in enumerate(
                        zip(images, names, results)):
                    with cols[i % 4]:
                        st.image(img, use_container_width=True)
                        st.caption(f"{name}\n-> **{class_names[idx]}**")
