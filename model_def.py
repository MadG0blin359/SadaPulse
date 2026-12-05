"""The deployed classifier head for SadaPulse.

This file is deliberately standalone: Streamlit Community Cloud clones only this
directory, so it cannot import from the Kaggle-side `src/` package.  The layer
order and sizes mirror `src/models.py::EmotionMLP` exactly, which is what makes
`load_state_dict` on the exported weights succeed.

Keep the two definitions in step.  `src/export_artifacts.py --selftest` checks
that this file still declares the expected layers.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
import torch.nn as nn


class EmotionMLP(nn.Module):
    """`Linear(D,256) -> LayerNorm -> GELU -> Dropout(.3) -> Linear(256,128)
    -> GELU -> Dropout(.2) -> Linear(128,C)`, the plan's section 7.2 head."""

    def __init__(self, in_dim: int, n_classes: int,
                 hidden: tuple[int, int] = (256, 128),
                 dropout: tuple[float, float] = (0.3, 0.2)):
        super().__init__()
        first, second = hidden
        self.net = nn.Sequential(
            nn.Linear(in_dim, first),
            nn.LayerNorm(first),
            nn.GELU(),
            nn.Dropout(dropout[0]),
            nn.Linear(first, second),
            nn.GELU(),
            nn.Dropout(dropout[1]),
            nn.Linear(second, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def load_config(weights_dir: Path) -> dict:
    return json.loads((weights_dir / "config.json").read_text(encoding="utf-8"))


def load_labels(weights_dir: Path) -> list[str]:
    payload = json.loads((weights_dir / "label_encoder.json").read_text(encoding="utf-8"))
    return list(payload["classes"])


def load_head(weights_dir: Path, config: dict | None = None) -> tuple[EmotionMLP, dict]:
    """Rebuild the head and load the exported weights; CPU and eval mode only."""
    config = config or load_config(weights_dir)
    model = EmotionMLP(
        in_dim=int(config["in_dim"]),
        n_classes=len(config["classes"]),
        hidden=tuple(config.get("hidden", (256, 128))),
        dropout=tuple(config.get("dropout", (0.3, 0.2))),
    )
    state = torch.load(weights_dir / "sadapulse_classifier.pt", map_location="cpu")
    model.load_state_dict(state)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model, config
