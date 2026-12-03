import numpy as np
from torch import nn


class MLP(nn.Module):
    def __init__(self, input_shape, hidden_shape, output_shape):
        super().__init__()

        init = lambda m: (nn.init.orthogonal_(m.weight, gain=np.sqrt(2)), nn.init.zeros_(m.bias))

        self.trunk = nn.Sequential(
            nn.Linear(input_shape,  hidden_shape).apply(init), nn.ReLU(),
            nn.Linear(hidden_shape, hidden_shape).apply(init), nn.ReLU(),
            nn.Linear(hidden_shape, output_shape).apply(init), nn.ReLU()
        )

    def forward(self, input_features):
        return self.trunk(input_features)

class CNN(nn.Module):
    def __init__(self, input_channels, hidden_channels, output_channels):
        super().__init__()

        init = lambda m: (nn.init.orthogonal_(m.weight, gain=np.sqrt(2)), nn.init.zeros_(m.bias))

        self.trunk = nn.Sequential(
            nn.Conv2d(input_channels,  hidden_channels, kernel_size=4, stride=2, padding=1).apply(init), nn.ReLU(),
            nn.Conv2d(hidden_channels, hidden_channels, kernel_size=4, stride=2, padding=1).apply(init), nn.ReLU(),
            nn.Conv2d(hidden_channels, output_channels, kernel_size=4, stride=2, padding=1).apply(init), nn.ReLU()
        )

    def forward(self, input_features):
        return self.trunk(input_features)

class InvertedCNN(nn.Module):
    def __init__(self, input_channels, hidden_channels, output_channels):
        super().__init__()

        init = lambda m: (nn.init.orthogonal_(m.weight, gain=np.sqrt(2)), nn.init.zeros_(m.bias))

        self.trunk = nn.Sequential(
            nn.ConvTranspose2d(input_channels,  hidden_channels, 4, stride=2, padding=1).apply(init), nn.ReLU(),
            nn.ConvTranspose2d(hidden_channels, hidden_channels, 4, stride=2, padding=1).apply(init), nn.ReLU(),
            nn.ConvTranspose2d(hidden_channels, output_channels, 4, stride=2, padding=1).apply(init)
        )

    def forward(self, input_features):
        return self.trunk(input_features)