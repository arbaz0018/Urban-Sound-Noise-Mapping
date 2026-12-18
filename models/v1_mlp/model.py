import torch
import torch.nn as nn


class MLP(nn.Module):

    def __init__(self, num_classes=50):

        super(MLP, self).__init__()

        self.network = nn.Sequential(

            nn.Flatten(),

            nn.Linear(128 * 216, 1024),
            nn.ReLU(),
            nn.BatchNorm1d(1024),
            nn.Dropout(0.3),

            nn.Linear(1024, 512),
            nn.ReLU(),
            nn.BatchNorm1d(512),
            nn.Dropout(0.3),

            nn.Linear(512, 256),
            nn.ReLU(),

            nn.Linear(256, num_classes)
        )

    def forward(self, x):

        return self.network(x)