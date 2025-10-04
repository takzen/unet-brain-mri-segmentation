# app.py
import streamlit as st
from PIL import Image
import torch
from torchvision import transforms
import numpy as np
import cv2

# Import our U-Net model definition
from model import UNet

# --- Configuration ---
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MODEL_PATH = 'unet_brain_mri.pth'

# --- Load Model ---
# Use cache to load the model only once
@st.cache_resource
def load_model(path: str):
    """Loads the pre-trained U-Net model."""
    # Initialize the model architecture
    model = UNet(n_channels=3, n_classes=1)
    # Load the trained weights
    model.load_state_dict(torch.load(path, map_location=torch.device(DEVICE)))
    # Move the model to the selected device
    model.to(DEVICE)
    # Set the model to evaluation mode
    model.eval()
    return model

try:
    model = load_model(MODEL_PATH)
except FileNotFoundError:
    st.error(f"Error: Model file not found at `{MODEL_PATH}`. Please run `train.py` first.")
    st.stop()

# --- Image Transformations ---
# These must be the same as the transformations used during training
transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
])

# --- Streamlit App ---
st.set_page_config(page_title="Brain MRI Segmentation", layout="wide")
st.title("🧠 Brain MRI Tumor Segmentation with U-Net")
st.write("Upload an MRI image of a brain, and the U-Net model will predict the tumor mask.")

uploaded_file = st.file_uploader("Choose an MRI image...", type=["jpg", "jpeg", "png", "tif"])

if uploaded_file is not None:
    # Open the uploaded image
    image = Image.open(uploaded_file).convert("RGB")
    
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Original Image")
        st.image(image, caption='Uploaded MRI Image', use_container_width=True)

    with col2:
        st.subheader("Segmentation Result")
        # A button to trigger the prediction
        if st.button("Segment Tumor"):
            with st.spinner("Processing..."):
                # 1. Preprocess the image
                input_tensor = transform(image).unsqueeze(0).to(DEVICE)

                # 2. Make a prediction
                with torch.no_grad(): # Disable gradient calculation for inference
                    output = model(input_tensor)
                
                # 3. Post-process the output to get a binary mask
                preds = torch.sigmoid(output)
                preds = (preds > 0.5).float() # Apply threshold to get 0s and 1s

                # Convert tensor to a numpy array, remove batch and channel dims
                pred_mask = preds.squeeze().cpu().numpy()

                # --- Create Overlay Image ---
                # Convert original PIL image to numpy array for OpenCV
                original_img_np = np.array(image)
                # Create an empty, black image for the color mask
                color_mask = np.zeros_like(original_img_np)
                
                # Resize the predicted mask to match the original image's size
                pred_mask_resized = cv2.resize(pred_mask, (original_img_np.shape[1], original_img_np.shape[0]))
                
                # Ensure the resized mask is binary (0 or 1) for indexing
                pred_mask_resized = (pred_mask_resized > 0.5).astype(np.uint8)
                
                # Where the mask is 1 (tumor), set the color mask to red
                color_mask[pred_mask_resized == 1] = [255, 0, 0] 
                
                # Blend the original image and the color mask
                overlayed_img = cv2.addWeighted(original_img_np, 1, color_mask, 0.5, 0)
                
                st.image(overlayed_img, caption='Predicted Tumor (Overlay)', use_container_width=True)
                st.info("The red overlay indicates the area predicted by the model as a tumor.")