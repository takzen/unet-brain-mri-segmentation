# Brain MRI Segmentation with U-Net in PyTorch

### An interactive deep learning application for semantic segmentation of brain tumors in MRI scans, implementing the U-Net architecture with PyTorch.

![Python](https://img.shields.io/badge/Python-3.9+-blue?logo=python) ![Streamlit](https://img.shields.io/badge/Streamlit-1.50.0-orange?logo=streamlit) ![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red?logo=pytorch) ![OpenCV](https://img.shields.io/badge/OpenCV-4.12-blue?logo=opencv)

## 🚀 Overview

This project demonstrates a senior-level approach to a complex computer vision task: **semantic segmentation**. The application serves as a proof-of-concept for a medical imaging analysis tool. It takes a brain MRI scan as input and uses a deep neural network to predict a pixel-level mask, highlighting areas identified as a tumor.

The core of the project is a from-scratch implementation of the renowned **U-Net architecture**, a convolutional neural network specifically designed for biomedical image segmentation. The entire MLOps lifecycle is covered, from creating a custom data pipeline to training the model and deploying it in a user-friendly Streamlit application.

## ✨ Key Features & Techniques

*   **Deep Learning for Segmentation:** Implements a complete deep learning pipeline for a pixel-level classification task, moving beyond simple image classification or object detection.
*   **U-Net Architecture Implementation:** Features a full, from-scratch implementation of the U-Net architecture in PyTorch (`model.py`), demonstrating a deep understanding of neural network components like convolutional layers, pooling, and skip connections.
*   **Custom PyTorch Data Pipeline:** Showcases the ability to work with non-standard datasets by creating a custom `torch.utils.data.Dataset` class (`dataset.py`) to handle the specific file structure of image-mask pairs.
*   **End-to-End Model Training:** The `train.py` script covers the entire training and validation lifecycle, including:
    *   Data loading and splitting.
    *   A robust training loop with a `BCEWithLogitsLoss` function.
    *   A validation loop that monitors performance on unseen data using the **Dice Score**, a standard metric for segmentation tasks.
    *   Logic to save only the best-performing model based on validation metrics.
*   **Interactive Inference Application:** A user-friendly **Streamlit** app (`app.py`) loads the pre-trained model to perform instant segmentation on user-uploaded images, visualizing the predicted mask as a semi-transparent overlay.
*   **GPU Acceleration:** The training script and inference app are configured to automatically leverage a CUDA-enabled GPU if available (`DEVICE = "cuda"`), demonstrating an understanding of high-performance computing in deep learning.

## 🛠️ How to Run

1.  **Clone the repository:**
    ```bash
    git clone https://github.com/takzen/unet-brain-mri-segmentation.git
    cd unet-brain-mri-segmentation
    ```

2.  **Download the Dataset:**
    *   Download the "LGG MRI Segmentation" dataset from [Kaggle](https://www.kaggle.com/datasets/mateuszbuda/lgg-mri-segmentation).
    *   Unzip the file and move all the patient folders (e.g., `TCGA_CS_4941_...`) into the `data/` directory in your project.

3.  **Create a virtual environment and install dependencies:**
    ```bash
    # Create and activate the virtual environment
    uv venv
    source .venv/bin/activate  # On Windows: .venv\Scripts\activate

    # Install PyTorch with CUDA support (recommended if you have an NVIDIA GPU)
    # Get the command from: https://pytorch.org/get-started/locally/
    # Example: uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128

    # Install other dependencies
    uv pip install -r requirements.txt
    ```

4.  **Train the U-Net Model (Offline Step):**
    *   Run the training script from your terminal. This will take a significant amount of time, especially on a CPU.
        ```bash
        python train.py
        ```
    *   This will create the `unet_brain_mri.pth` file containing the trained model weights.

5.  **Run the Streamlit Application (Online Step):**
    ```bash
    streamlit run app.py
    ```
    Upload any of the `.tif` images (not the `_mask.tif` files) from the dataset to see the results.

## 🖼️ Showcase

| 1. User Uploads an MRI Scan | 2. U-Net Predicts the Tumor Mask |
| :---: | :---: |
| ![MRI Upload](images/01_mri_upload.png) | ![Tumor Segmentation Overlay](images/02_segmentation_result.png) |
| *A user selects a brain MRI scan from the dataset.* | *The application processes the image and displays the model's prediction as a red overlay, highlighting the segmented tumor area.* |