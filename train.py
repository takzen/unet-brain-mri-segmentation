# train.py
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from torchvision import transforms
import os

# Import our custom classes
from dataset import BrainMRIDataset
from model import UNet

# --- Helper Function for Metrics ---
def dice_score(preds, targets, smooth=1e-6):
    """Calculates the Dice score."""
    preds = torch.sigmoid(preds)
    preds = (preds > 0.5).float()
    
    intersection = (preds * targets).sum()
    union = preds.sum() + targets.sum()
    
    dice = (2. * intersection + smooth) / (union + smooth)
    return dice

# --- THIS IS THE FIX: Define the custom dataset class at the top level ---
# Now it's a global object, which can be "pickled" and sent to child processes.
class CustomDataset(BrainMRIDataset):
    def __init__(self, root_dir, image_transform, mask_transform):
        super().__init__(root_dir)
        self.image_transform = image_transform
        self.mask_transform = mask_transform

    def __getitem__(self, index):
        image, mask = super().__getitem__(index)
        return self.image_transform(image), self.mask_transform(mask)


# --- Main Training Function ---
def main():
    # --- Configuration ---
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {DEVICE}")

    DATA_DIR = 'data/'
    MODEL_SAVE_PATH = 'unet_brain_mri.pth'
    NUM_EPOCHS = 10
    BATCH_SIZE = 8
    LEARNING_RATE = 1e-4

    # --- Data Preparation ---
    transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((128, 128)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    ])

    mask_transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((128, 128)),
        transforms.ToTensor()
    ])

    # Now we create an instance of the global class
    full_dataset = CustomDataset(root_dir=DATA_DIR, image_transform=transform, mask_transform=mask_transform)

    train_size = int(0.8 * len(full_dataset))
    val_size = len(full_dataset) - train_size
    train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size])

    print(f"Training set size: {len(train_dataset)}")
    print(f"Validation set size: {len(val_dataset)}")

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=4)

    # --- Model, Loss, and Optimizer ---
    model = UNet(n_channels=3, n_classes=1).to(DEVICE)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    # --- Training and Validation Loop ---
    print("\n--- Starting Training & Validation ---")
    best_val_dice = 0.0

    for epoch in range(NUM_EPOCHS):
        model.train()
        running_loss = 0.0
        for images, masks in train_loader:
            images, masks = images.to(DEVICE), masks.to(DEVICE)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, masks)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
        
        avg_train_loss = running_loss / len(train_loader)

        model.eval()
        total_val_dice = 0.0
        with torch.no_grad():
            for images, masks in val_loader:
                images, masks = images.to(DEVICE), masks.to(DEVICE)
                outputs = model(images)
                dice = dice_score(outputs, masks)
                total_val_dice += dice.item()
                
        avg_val_dice = total_val_dice / len(val_loader)
        
        print(f"Epoch [{epoch+1}/{NUM_EPOCHS}] -> Train Loss: {avg_train_loss:.4f} | Validation Dice Score: {avg_val_dice:.4f}")

        if avg_val_dice > best_val_dice:
            best_val_dice = avg_val_dice
            torch.save(model.state_dict(), MODEL_SAVE_PATH)
            print(f"  -> New best model saved with Dice Score: {best_val_dice:.4f}")

    print("--- Training Finished ---")
    print(f"Best model saved to {MODEL_SAVE_PATH} with a final Dice Score of {best_val_dice:.4f}")


if __name__ == '__main__':
    main()