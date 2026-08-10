import torch.nn as nn

from torchvision.models import (
    densenet121,
    DenseNet121_Weights
)


def get_binary_densenet121():

    model = densenet121(
        weights=DenseNet121_Weights.DEFAULT
    )

    model.classifier = nn.Sequential(
        nn.Linear(model.classifier.in_features, 512),
        nn.ReLU(),
        nn.BatchNorm1d(512),
        nn.Dropout(0.3),

        nn.Linear(512, 128),
        nn.ReLU(),
        nn.BatchNorm1d(128),
        nn.Dropout(0.2),

        nn.Linear(128, 1)
    )

    # freeze all layers first
    for param in model.parameters():
        param.requires_grad = False

    # unfreeze denseblock2 also for better feature adaptation
    # for param in model.features.denseblock2.parameters():
    #     param.requires_grad = True

    # for param in model.features.transition2.parameters():
    #     param.requires_grad = True

    # unfreeze deeper feature layers
    for param in model.features.denseblock3.parameters():
        param.requires_grad = True

    for param in model.features.transition3.parameters():
        param.requires_grad = True

    for param in model.features.denseblock4.parameters():
        param.requires_grad = True

    for param in model.features.norm5.parameters():
        param.requires_grad = True

    # unfreeze classifier
    for param in model.classifier.parameters():
        param.requires_grad = True

    return model