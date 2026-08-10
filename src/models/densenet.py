import torch.nn as nn
from torchvision import models

def get_densenet121():
    from torchvision.models import densenet121, DenseNet121_Weights

    model = densenet121(
        weights=DenseNet121_Weights.DEFAULT
    )

    model.classifier = nn.Sequential(

        nn.Linear(
            model.classifier.in_features,
            256
        ),

        nn.ReLU(),

        nn.Dropout(0.3),

        nn.Linear(256, 1)
    )

    # Freeze all layers
    for param in model.parameters():
        param.requires_grad = False

    # Unfreeze last block
    for param in model.features.denseblock4.parameters():
        param.requires_grad = True

    for param in model.classifier.parameters():
        param.requires_grad = True

    return model