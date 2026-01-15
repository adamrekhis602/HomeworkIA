import torch
import torch.nn as nn
from torchvision import models

def load_model(name):
    if name=="alexnet":
        model = models.alexnet(weights="IMAGENET1K_V1")
        model.classifier[6] = nn.Linear(4096,2)

    elif name=="vgg19":
        model = models.vgg19(weights="IMAGENET1K_V1")
        model.classifier[6] = nn.Linear(4096,2)

    elif name=="googlenet":
        model = models.googlenet(weights="IMAGENET1K_V1")
        model.fc = nn.Linear(1024,2)

    elif name=="resnet101":
        model = models.resnet101(weights="IMAGENET1K_V1")
        model.fc = nn.Linear(2048,2)

    return model

model = load_model("vgg19")
print(sum(p.numel() for p in model.parameters()))
