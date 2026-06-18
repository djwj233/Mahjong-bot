import torch
from torch import nn
import torch.nn.functional as F


RICH_V1_CHANNELS = 24


class ResidualBlock(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(width, width, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(width),
            nn.ReLU(True),
            nn.Conv2d(width, width, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(width),
        )

    def forward(self, x):
        return F.relu(x + self.net(x), inplace=True)


class RichV1Policy(nn.Module):
    def __init__(self, channels=RICH_V1_CHANNELS, width=128, blocks=4, dropout=0.08):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(channels, width, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(width),
            nn.ReLU(True),
        )
        self.blocks = nn.Sequential(*[ResidualBlock(width) for _ in range(blocks)])
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(width * 4 * 9, 512),
            nn.ReLU(True),
            nn.Dropout(dropout),
            nn.Linear(512, 235),
        )

    def forward(self, input_dict):
        self.train(mode=input_dict.get('is_training', False))
        obs = input_dict['obs']['observation'].float()
        logits = self.head(self.blocks(self.stem(obs)))
        action_mask = input_dict['obs']['action_mask'].float()
        inf_mask = torch.clamp(torch.log(action_mask), -1e38, 1e38)
        return logits + inf_mask
