import os
import glob
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from torchvision.models import ResNet18_Weights

from sklearn.metrics import confusion_matrix, accuracy_score

# Configuration
DATASET_PATH = 'BoneFractureYolo8'
CLASSES = ['elbow positive', 'fingers positive', 'forearm fracture', 'humerus fracture', 'humerus', 'shoulder fracture', 'wrist positive']
BATCH_SIZE = 16
EPOCHS = 1
LEARNING_RATE = 0.001
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def analyze_dataset_and_plot():
    """Reads YOLO label directories, counts class occurrences and plots a bar chart."""
    print("Analyzing dataset...")
    splits = ['train', 'valid']
    class_counts = {i: 0 for i in range(len(CLASSES))}
    
    for split in splits:
        label_dir = os.path.join(DATASET_PATH, split, 'labels')
        if not os.path.exists(label_dir):
            continue
        
        for label_file in glob.glob(os.path.join(label_dir, '*.txt')):
            with open(label_file, 'r') as f:
                lines = f.readlines()
                for line in lines:
                    class_id = int(line.strip().split()[0])
                    if class_id in class_counts:
                        class_counts[class_id] += 1
                        
    # Create plot
    plt.figure(figsize=(10, 6))
    df = pd.DataFrame({'Class': CLASSES, 'Count': [class_counts[i] for i in range(len(CLASSES))]})
    sns.barplot(data=df, x='Count', y='Class', palette='viridis')
    plt.title('Dataset Class Distribution (Bone Fracture)')
    plt.xlabel('Number of Bounding Boxes')
    plt.ylabel('Fracture Type / Class')
    plt.tight_layout()
    plt.savefig('dataset_description.png')
    print("Saved dataset description chart to dataset_description.png")
    plt.close()

class YoloCropDataset(Dataset):
    """Custom Dataset that reads YOLO files, crops bounding boxes, and returns them as classification samples."""
    def __init__(self, dataset_path, split, transform=None):
        self.dataset_path = dataset_path
        self.split = split
        self.transform = transform
        self.samples = [] # List of tuples (img_path, class_id, bbox)
        self.load_samples()

    def load_samples(self):
        label_dir = os.path.join(self.dataset_path, self.split, 'labels')
        img_dir = os.path.join(self.dataset_path, self.split, 'images')
        
        if not os.path.exists(label_dir) or not os.path.exists(img_dir):
            return
            
        for label_file in glob.glob(os.path.join(label_dir, '*.txt')):
            img_filename = os.path.basename(label_file).replace('.txt', '.jpg')
            img_path = os.path.join(img_dir, img_filename)
            
            # Sometimes YOLO outputs .png depending on config, check if needed
            if not os.path.exists(img_path):
                img_path = img_path.replace('.jpg', '.png')
            
            if not os.path.exists(img_path):
                continue
                
            with open(label_file, 'r') as f:
                lines = f.readlines()
                for line in lines:
                    parts = line.strip().split()
                    if len(parts) >= 5:
                        class_id = int(parts[0])
                        cx, cy, w, h = map(float, parts[1:5])
                        self.samples.append((img_path, class_id, (cx, cy, w, h)))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, class_id, (cx, cy, w_prop, h_prop) = self.samples[idx]
        img = cv2.imread(img_path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        fh, fw, _ = img.shape
        x_center, y_center = int(cx * fw), int(cy * fh)
        width, height = int(w_prop * fw), int(h_prop * fh)
        
        x_min = max(0, int(x_center - width / 2))
        y_min = max(0, int(y_center - height / 2))
        x_max = min(fw, int(x_center + width / 2))
        y_max = min(fh, int(y_center + height / 2))
        
        crop = img[y_min:y_max, x_min:x_max]
        if crop.size == 0 or crop.shape[0] == 0 or crop.shape[1] == 0:
            # Fallback to whole image if crop somehow fails
            crop = img
            
        from PIL import Image
        crop = Image.fromarray(crop)
        
        if self.transform:
            crop = self.transform(crop)
            
        return crop, class_id

def create_model(num_classes):
    model = models.resnet18(weights=ResNet18_Weights.DEFAULT)
    num_ftrs = model.fc.in_features
    model.fc = nn.Linear(num_ftrs, num_classes)
    return model

def train_and_evaluate():
    print("Setting up PyTorch Dataset and DataLoader...")
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    train_dataset = YoloCropDataset(DATASET_PATH, 'train', transform=transform)
    val_dataset = YoloCropDataset(DATASET_PATH, 'valid', transform=transform)
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    print(f"Training samples: {len(train_dataset)}, Validation samples: {len(val_dataset)}")
    
    if len(train_dataset) == 0 or len(val_dataset) == 0:
        print("Dataset not loaded correctly. Please check DATASET_PATH and file extensions.")
        return

    model = create_model(len(CLASSES)).to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    print("Starting Training Loop...")
    for epoch in range(EPOCHS):
        model.train()
        running_loss = 0.0
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)
            
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()
            
        print(f"Epoch [{epoch+1}/{EPOCHS}] Loss: {running_loss/len(train_loader):.4f}")

    print("Starting Validation and Metric Calculation...")
    model.eval()
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for inputs, labels in val_loader:
            inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)
            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    # Calculate Accuracy
    acc = accuracy_score(all_labels, all_preds)
    print(f"\nModel Evaluation complete.")
    print(f"Overall Accuracy: {acc*100:.2f}%\n")

    # Confusion Matrix
    cm = confusion_matrix(all_labels, all_preds, labels=range(len(CLASSES)))
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=CLASSES, yticklabels=CLASSES)
    plt.title('Confusion Matrix - Validation Set')
    plt.ylabel('True Class')
    plt.xlabel('Predicted Class')
    plt.tight_layout()
    plt.savefig('confusion_matrix.png')
    print("Saved confusion matrix to confusion_matrix.png")

if __name__ == '__main__':
    # 1. Dataset Description
    analyze_dataset_and_plot()
    
    # 2. CNN Training & Evaluation Metrics
    train_and_evaluate()
