"""ResNet3D encoder + a single self-attention block at the bottleneck.

Motivation: the ESP grid encodes an electrostatic potential field, which is
inherently long-range (a charge on one side of the antibody affects the
field everywhere, not just its local neighborhood) - a plain conv trunk's
receptive field only grows local-to-global slowly through depth. A single
global self-attention pass at the bottleneck lets every spatial position
attend to every other one directly, in one step.

Deliberately ONE attention block, not attention throughout - the earlier
`bigenc` experiment showed that scaling up ResNet3D capacity without a
matched training budget overfits badly on this project's tiny (56-antibody)
labeled set and even its ~5-6k-structure unlabeled SSL corpus. Wrapping the
existing (proven, best-generalizing) small ResNet3DModule trunk and adding
attention only at the end keeps the added-parameter count small (tens of
thousands, not millions) instead of repeating that mistake.

Self-attention over the trunk's raw spatial output would be prohibitively
expensive: forward_spatial_features returns a 24^3 grid by default (with a
96^3 input), i.e. ~13.8k spatial positions - a full attention matrix would
be ~13.8k^2 ~= 191M entries per sample. attn_pool downsamples that to 12^3
(~1.7k positions, ~3M entries) before attention, which is cheap.
"""
from quannet.models.resnet3d.model import ResNet3DModule

import torch
import torch.nn as nn


class SelfAttention3D(nn.Module):
    """SAGAN-style (Zhang et al., 2018) single-head self-attention over a 3-D
    feature map's flattened spatial positions.

    `gamma` is a learnable scalar initialized to 0, so the block starts as an
    identity function (output == input) and the model only learns to use
    attention as far as it actually helps - this avoids destabilizing an
    otherwise-working conv trunk at the start of training.
    """

    def __init__(self, channels: int, key_channels: int = None):
        super().__init__()
        key_channels = key_channels or max(channels // 8, 1)
        self.query = nn.Conv3d(channels, key_channels, kernel_size=1)
        self.key = nn.Conv3d(channels, key_channels, kernel_size=1)
        self.value = nn.Conv3d(channels, channels, kernel_size=1)
        self.gamma = nn.Parameter(torch.zeros(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, d, h, w = x.shape
        n = d * h * w
        q = self.query(x).view(b, -1, n).permute(0, 2, 1)  # (B, N, C')
        k = self.key(x).view(b, -1, n)  # (B, C', N)
        attn = torch.softmax(torch.bmm(q, k) / (k.shape[1] ** 0.5), dim=-1)  # (B, N, N)
        v = self.value(x).view(b, c, n)  # (B, C, N)
        out = torch.bmm(v, attn.permute(0, 2, 1)).view(b, c, d, h, w)
        return x + self.gamma * out


class AttnResNet3DModule(nn.Module):
    def __init__(
        self,
        n_channels=(4, 8, 16, 32),
        n_blocks=(2, 2, 2, 2),
        dropout_p: float = 0.1,
        attn_downsample: int = 2,
    ):
        super().__init__()
        self.trunk = ResNet3DModule(n_channels=n_channels, n_blocks=n_blocks, dropout_p=dropout_p)
        channels = n_channels[-1]
        self.attn_pool = nn.Sequential(
            nn.Conv3d(channels, channels, kernel_size=3, stride=attn_downsample, padding=1),
            nn.BatchNorm3d(channels),
            nn.ReLU(),
        )
        self.attn = SelfAttention3D(channels)
        self.dropout = nn.Dropout(dropout_p)
        self.fc = nn.Sequential(nn.Linear(channels, 1))

    # Pass-through aliases so code written against ResNet3DModule's
    # conv/bn/blocks attributes (e.g. FrozenEncoderModel's freeze logic in
    # scripts/finetune_ssl_resnet.py, FusionModel.freeze_esp_encoder) keeps
    # working unmodified regardless of which encoder class is in play - only
    # the trunk gets frozen, the attention adapter on top stays trainable.
    @property
    def conv(self):
        return self.trunk.conv

    @property
    def bn(self):
        return self.trunk.bn

    @property
    def blocks(self):
        return self.trunk.blocks

    def forward_spatial_features(self, x: torch.Tensor) -> torch.Tensor:
        x = self.trunk.forward_spatial_features(x)
        x = self.attn_pool(x)
        x = self.attn(x)
        return x

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        x = self.forward_spatial_features(x)
        x = x.view(x.shape[0], x.shape[1], -1).mean(dim=-1)
        return x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.forward_features(x)
        x = self.dropout(x)
        return self.fc(x)
