import json
import random

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from utils import find_path

# Reproducibility
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.use_deterministic_algorithms(True)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

device = torch.device("cpu")

# Data: data.zip extracted into data/hw08-hair (train/, test/)
data_dir = find_path("hw08-hair")
out_dir = find_path("08-deep-learning")

normalize = transforms.Normalize(
    mean=[0.485, 0.456, 0.406],
    std=[0.229, 0.224, 0.225],
)

evaluation_transform = transforms.Compose([
    transforms.Resize((200, 200), interpolation=transforms.InterpolationMode.BILINEAR),
    transforms.ToTensor(),
    normalize,
])

train_transform_augmented = transforms.Compose([
    transforms.Resize((200, 200), interpolation=transforms.InterpolationMode.BILINEAR),
    transforms.RandomRotation(50, interpolation=transforms.InterpolationMode.NEAREST),
    transforms.RandomResizedCrop(
        200,
        scale=(0.9, 1.0),
        ratio=(0.9, 1.1),
        interpolation=transforms.InterpolationMode.BILINEAR,
    ),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    normalize,
])

train_dataset = datasets.ImageFolder(data_dir / "train", transform=evaluation_transform)
evaluation_dataset = datasets.ImageFolder(data_dir / "test", transform=evaluation_transform)
print(f"train={len(train_dataset)} eval={len(evaluation_dataset)} classes={train_dataset.class_to_idx}")

train_loader = DataLoader(
    train_dataset,
    batch_size=20,
    shuffle=True,
    num_workers=0,
    generator=torch.Generator().manual_seed(SEED),
)
evaluation_loader = DataLoader(
    evaluation_dataset,
    batch_size=20,
    shuffle=False,
    num_workers=0,
)


class HairModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 32, kernel_size=3, stride=1, padding=0)
        self.pool = nn.MaxPool2d(kernel_size=2)
        self.hidden = nn.Linear(32 * 99 * 99, 64)
        self.output = nn.Linear(64, 1)

    def forward(self, x):
        x = self.pool(nn.functional.relu(self.conv(x)))
        x = x.flatten(start_dim=1)
        x = nn.functional.relu(self.hidden(x))
        return self.output(x)  # logits, no sigmoid


model = HairModel().to(device)
criterion = nn.BCEWithLogitsLoss()
optimizer = torch.optim.SGD(model.parameters(), lr=0.002, momentum=0.8)


# Q1: Loss function
# single logit output -> sigmoid + binary cross entropy
print("Q1: nn.BCEWithLogitsLoss()")


# Q2: Parameter count
n_params = sum(p.numel() for p in model.parameters())
print(f"Q2: trainable parameters = {n_params}")


def evaluate(model, loader):
    model.eval()
    loss_sum, correct, total = 0.0, 0, 0
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device).float().unsqueeze(1)
            logits = model(images)
            loss = criterion(logits, labels)
            loss_sum += loss.item() * images.size(0)
            correct += ((torch.sigmoid(logits) >= 0.5) == labels).sum().item()
            total += labels.size(0)
    return loss_sum / total, correct / total


def train(model, loader, epochs=10):
    history = {
        "train_loss": [],
        "train_accuracy": [],
        "evaluation_loss": [],
        "evaluation_accuracy": [],
    }
    for epoch in range(epochs):
        model.train()
        loss_sum, correct, total = 0.0, 0, 0
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device).float().unsqueeze(1)
            optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * images.size(0)
            correct += ((torch.sigmoid(logits) >= 0.5) == labels).sum().item()
            total += labels.size(0)

        eval_loss, eval_acc = evaluate(model, evaluation_loader)
        history["train_loss"].append(loss_sum / total)
        history["train_accuracy"].append(correct / total)
        history["evaluation_loss"].append(eval_loss)
        history["evaluation_accuracy"].append(eval_acc)
        print(
            f"  epoch {epoch + 1:2d}: "
            f"loss={loss_sum / total:.4f} acc={correct / total:.4f} "
            f"eval_loss={eval_loss:.4f} eval_acc={eval_acc:.4f}"
        )
    return history


# Q3 & Q4: Baseline training (no augmentation)
print("Baseline training")
history_baseline = train(model, train_loader)
with open(out_dir / "history_baseline.json", "w") as f:
    json.dump(history_baseline, f, indent=2)

median_acc = np.median(history_baseline["train_accuracy"])
print(f"Q3: median train_accuracy = {round(median_acc, 2)}")

std_loss = np.std(history_baseline["train_loss"], ddof=0)
print(f"Q4: std train_loss = {round(std_loss, 3)}")


# Q5 & Q6: Augmentation, same model and optimizer, 10 more epochs
augmented_dataset = datasets.ImageFolder(data_dir / "train", transform=train_transform_augmented)
augmented_loader = DataLoader(
    augmented_dataset,
    batch_size=20,
    shuffle=True,
    num_workers=0,
    generator=torch.Generator().manual_seed(SEED + 1),
)

print("Augmented training")
history_augmented = train(model, augmented_loader)
with open(out_dir / "history_augmented.json", "w") as f:
    json.dump(history_augmented, f, indent=2)

mean_eval_loss = np.mean(history_augmented["evaluation_loss"])
print(f"Q5: mean evaluation_loss = {round(mean_eval_loss, 3)}")

mean_last5_acc = np.mean(history_augmented["evaluation_accuracy"][-5:])
print(f"Q6: mean evaluation_accuracy (last 5) = {round(mean_last5_acc, 2)}")
