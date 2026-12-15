
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import Dataset
from torchvision import models, transforms
from sklearn.metrics import accuracy_score, roc_auc_score

IMG_SIZE = 224
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]  # ImageNet stats


def get_transforms(train: bool):
    if train:
        return transforms.Compose([
            transforms.RandomAffine(degrees=10, translate=(0.05, 0.05), scale=(0.9, 1.1)),
            transforms.ColorJitter(brightness=0.2, contrast=0.2),
            transforms.ToTensor(),
            transforms.Normalize(MEAN, STD),
        ])
    return transforms.Compose([transforms.ToTensor(), transforms.Normalize(MEAN, STD)])


def load_gray_resized(path):
    img = Image.open(path).convert("L")
    img = Image.fromarray(np.array(img))  # detach from file handle
    from PIL import ImageOps
    img = ImageOps.autocontrast(img, cutoff=1)
    img = img.resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
    return img.convert("RGB")


class CXRDataset(Dataset):
    def __init__(self, csv_path, train=False):
        self.df = pd.read_csv(csv_path)
        self.tf = get_transforms(train)
        self.images = [load_gray_resized(p) for p in self.df["path"]]
        self.labels = self.df["label"].astype(np.float32).values

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        return self.tf(self.images[i]), torch.tensor(self.labels[i])


def build_model(pretrained=True):
    try:
        weights = models.DenseNet121_Weights.IMAGENET1K_V1 if pretrained else None
        m = models.densenet121(weights=weights)
    except Exception as e:  # e.g. no internet to download weights
        print(f"[warn] could not load pretrained weights ({e}); using random init")
        m = models.densenet121(weights=None)
    m.classifier = nn.Linear(m.classifier.in_features, 1)
    return m


@torch.no_grad()
def predict_probs(model, loader, device):
    model.eval()
    probs, labels = [], []
    for x, y in loader:
        p = torch.sigmoid(model(x.to(device)).squeeze(1)).cpu().numpy()
        probs.append(p); labels.append(y.numpy())
    return np.concatenate(probs), np.concatenate(labels)


def compute_metrics(labels, probs, threshold=0.5):
    return {
        "accuracy": float(accuracy_score(labels, probs >= threshold)),
        "auc": float(roc_auc_score(labels, probs)),
    }
