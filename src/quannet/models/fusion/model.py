"""Fusion of the ESP-based ResNet3D structural branch with frozen ESM2
sequence embeddings.

Motivation: on the 56-antibody labeled set, the ESM2 (frozen embeddings) +
RidgeCV baseline (spearman 0.876) has beaten every ResNet3D variant tried so
far - from-scratch, VICReg-pretrained (small and bigenc), frozen linear
probe. Instead of treating the two as competing baselines, fuse the
structural (ESP) and sequence (ESM2) signals into one model and let the
regression head learn how much to weight each.
"""
from typing import Sequence
from quannet.models.resnet3d.model import ResNet3DModule
from quannet.models.resnet3d_attn.model import AttnResNet3DModule

import torch
import torch.nn as nn

ESM2_H_L_DIM = 2560  # facebook/esm2_t33_650M_UR50D: 1280-dim per chain, H+L concatenated


class FusionModel(nn.Module):
    def __init__(
        self,
        n_channels: Sequence[int] = (4, 8, 16, 32),
        n_blocks: Sequence[int] = (2, 2, 2, 2),
        esm_dim: int = ESM2_H_L_DIM,
        esm_proj_dim: int = 64,
        hidden_dim: int = 64,
        dropout: float = 0.3,
        attention: bool = False,
    ):
        super().__init__()
        encoder_cls = AttnResNet3DModule if attention else ResNet3DModule
        self.esp_encoder = encoder_cls(n_channels=n_channels, n_blocks=n_blocks, dropout_p=dropout)
        self.esm_proj = nn.Sequential(
            nn.Linear(esm_dim, esm_proj_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.head = nn.Sequential(
            nn.Linear(n_channels[-1] + esm_proj_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            # No final ReLU on the regression output - see resnet3d/cnn3d
            # KNOWN DRIFT notes: a ReLU head clamped every prediction to 0
            # against a checkpoint that never learned a positive-only range.
            nn.Linear(hidden_dim, 1),
        )
        self._frozen_esp_encoder = False

    def freeze_esp_encoder(self):
        """Linear-probe the structural branch: freeze conv/bn/blocks and keep
        them in eval() even while the rest of the model trains, so BatchNorm
        running stats don't drift away from what pretraining learned (same
        approach as FrozenEncoderModel in scripts/finetune_ssl_resnet.py).
        """
        self._frozen_esp_encoder = True
        for module in (self.esp_encoder.conv, self.esp_encoder.bn, self.esp_encoder.blocks):
            for p in module.parameters():
                p.requires_grad_(False)

    def train(self, mode: bool = True):
        super().train(mode)
        if self._frozen_esp_encoder:
            self.esp_encoder.conv.eval()
            self.esp_encoder.bn.eval()
            self.esp_encoder.blocks.eval()
        return self

    def forward(self, x_esp: torch.Tensor, x_esm: torch.Tensor) -> torch.Tensor:
        esp_feat = self.esp_encoder.forward_features(x_esp)
        esm_feat = self.esm_proj(x_esm)
        return self.head(torch.cat([esp_feat, esm_feat], dim=1))
