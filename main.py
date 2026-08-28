import os
import pandas as pd
from PIL import Image
from torch.utils.data import Dataset, DataLoader
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import transforms, models
from sklearn.metrics import classification_report, confusion_matrix
import numpy as np

class ImageCSVDataset(Dataset):
    def __init__(self, csv_file, img_dir, transform=None):
        self.df = pd.read_csv(csv_file)
        self.df.columns = self.df.columns.str.strip()  # ' cancer' -> 'cancer'
        self.img_dir = img_dir
        self.transform = transform

        print(f"{csv_file} columns:", list(self.df.columns))
        print(self.df.head(3))

        # Binary: 1 = cancer, 0 = not
        self.df['label'] = self.df['cancer'].astype(int)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_path = os.path.join(self.img_dir, row['filename'])
        image = Image.open(img_path).convert('RGB')
        label = int(row['label'])

        if self.transform:
            image = self.transform(image)

        return image, label

# -------------------------------------------------
# Transforms (MUST come before Dataset construction)
# -------------------------------------------------
train_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(15),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])

val_test_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])

# -------------------------------------------------
# 2. Transforms
# -------------------------------------------------
train_ds = ImageCSVDataset(
    csv_file='dataset/train/_classes.csv',
    img_dir='dataset/train',
    transform=train_transform
)

val_ds = ImageCSVDataset(
    csv_file='dataset/valid/_classes.csv',
    img_dir='dataset/valid',
    transform=val_test_transform
)

test_ds = ImageCSVDataset(
    csv_file='dataset/test/_classes.csv',
    img_dir='dataset/test',
    transform=val_test_transform
)

train_loader = DataLoader(train_ds, batch_size=32, shuffle=True,  num_workers=2)
val_loader   = DataLoader(val_ds,   batch_size=32, shuffle=False, num_workers=2)
test_loader  = DataLoader(test_ds,  batch_size=32, shuffle=False, num_workers=2)

# -------------------------------------------------
# 4. Model (transfer learning – very strong baseline)
# -------------------------------------------------
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
model.fc = nn.Linear(model.fc.in_features, 2)   # 2 classes: 0 = not cancer, 1 = cancer
model = model.to(device)

torch.save(model.state_dict(), "best_cancer_model.pth")