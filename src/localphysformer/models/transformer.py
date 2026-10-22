"""Compact temporal Transformer classifier for three-region POS signals."""

from __future__ import annotations

import torch
from torch import nn


class LocalPhysFormer(nn.Module):
    def __init__(
        self,
        *,
        sequence_length: int,
        input_channels: int = 3,
        d_model: int = 32,
        nhead: int = 4,
        num_layers: int = 2,
        dim_feedforward: int = 64,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        if sequence_length <= 0 or input_channels <= 0:
            raise ValueError("sequence_length and input_channels must be positive")
        if d_model % nhead:
            raise ValueError("d_model must be divisible by nhead")
        self.sequence_length = sequence_length
        self.input_channels = input_channels
        self.input_projection = nn.Linear(input_channels, d_model)
        self.class_token = nn.Parameter(torch.zeros(1, 1, d_model))
        self.position_embedding = nn.Parameter(
            torch.zeros(1, sequence_length + 1, d_model)
        )
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            layer,
            num_layers=num_layers,
            enable_nested_tensor=False,
        )
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(d_model, 1)
        nn.init.normal_(self.position_embedding, std=0.02)
        nn.init.normal_(self.class_token, std=0.02)

    def forward(self, windows: torch.Tensor) -> torch.Tensor:
        if windows.ndim != 3:
            raise ValueError("Input must have shape (batch, time, regions)")
        if windows.shape[1] != self.sequence_length:
            raise ValueError(
                f"Expected {self.sequence_length} timesteps, got {windows.shape[1]}"
            )
        if windows.shape[2] != self.input_channels:
            raise ValueError(
                f"Expected {self.input_channels} channels, got {windows.shape[2]}"
            )
        encoded = self.input_projection(windows)
        cls = self.class_token.expand(windows.shape[0], -1, -1)
        encoded = torch.cat((cls, encoded), dim=1) + self.position_embedding
        encoded = self.encoder(encoded)
        return self.classifier(self.dropout(self.norm(encoded[:, 0]))).squeeze(-1)


def count_parameters(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
