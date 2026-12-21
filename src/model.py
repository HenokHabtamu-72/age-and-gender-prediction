from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn

PUBLIC_MODEL_VARIANTS = ('baseline', 'improved_with_se')
LEGACY_MODEL_VARIANTS = ('improved',)
ALL_MODEL_VARIANTS = PUBLIC_MODEL_VARIANTS + LEGACY_MODEL_VARIANTS


def normalize_public_variant(variant: str) -> str:
    if variant not in PUBLIC_MODEL_VARIANTS:
        raise ValueError("variant must be one of: 'baseline', 'improved_with_se'")
    return variant


class SEModule(nn.Module):
    def __init__(self, channels: int, reduction: int = 8):
        super().__init__()
        hidden = max(8, channels // reduction)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(channels, hidden, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        scale = self.fc(self.pool(x))
        return x * scale


class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels, pool=True, use_se=False):
        super().__init__()
        layers = [
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        ]
        if use_se:
            layers.append(SEModule(out_channels))
        if pool:
            layers.append(nn.MaxPool2d(kernel_size=2))
        self.block = nn.Sequential(*layers)

    def forward(self, x):
        return self.block(x)


class MultiTaskCNN(nn.Module):
    def __init__(self, variant: str = 'baseline', dropout: float = 0.3, use_se: Optional[bool] = None):
        super().__init__()
        if variant not in ALL_MODEL_VARIANTS:
            raise ValueError("variant must be one of: 'baseline', 'improved_with_se' (legacy checkpoints may use 'improved')")
        if variant == 'baseline':
            channels = [32, 64, 128, 256]
            resolved_use_se = bool(use_se) if use_se is not None else False
        elif variant == 'improved_with_se':
            channels = [32, 64, 128, 256, 384]
            resolved_use_se = True
        else:
            channels = [32, 64, 128, 256, 384]
            resolved_use_se = bool(use_se)
        self.variant = variant
        self.use_se = resolved_use_se
        blocks = []
        in_ch = 3
        for out_ch in channels:
            blocks.append(ConvBlock(in_ch, out_ch, pool=True, use_se=resolved_use_se))
            in_ch = out_ch
        self.backbone = nn.Sequential(*blocks)
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.shared_fc = nn.Sequential(nn.Flatten(), nn.Linear(channels[-1], 256), nn.ReLU(inplace=True), nn.Dropout(dropout))
        self.age_head = nn.Sequential(nn.Linear(256, 128), nn.ReLU(inplace=True), nn.Dropout(dropout), nn.Linear(128, 1))
        self.gender_head = nn.Sequential(nn.Linear(256, 128), nn.ReLU(inplace=True), nn.Dropout(dropout), nn.Linear(128, 1))

    def forward(self, x):
        feats = self.backbone(x)
        feats = self.global_pool(feats)
        feats = self.shared_fc(feats)
        age = self.age_head(feats).squeeze(1)
        gender_logit = self.gender_head(feats).squeeze(1)
        return {'age': age, 'gender_logit': gender_logit, 'gender_prob': torch.sigmoid(gender_logit)}


# The original baseline also estimated an age bracket. Only these four
# parameters belonged to the retired head, which did not feed either output.
_LEGACY_BUCKET_KEYS = {
    'age_bucket_head.0.weight', 'age_bucket_head.0.bias',
    'age_bucket_head.3.weight', 'age_bucket_head.3.bias',
}


def resolve_checkpoint_model_options(ckpt: dict) -> tuple[str, bool]:
    variant = ckpt.get('variant', 'baseline')
    if variant not in ALL_MODEL_VARIANTS:
        raise ValueError(f'Unsupported checkpoint variant: {variant}')
    return variant, variant == 'improved_with_se' or bool(ckpt.get('use_se', False))


def load_model(checkpoint_path: Path, device: torch.device) -> tuple[MultiTaskCNN, dict]:
    """Load current checkpoints and the original three-head baseline."""
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=True)
    variant, use_se = resolve_checkpoint_model_options(ckpt)
    model = MultiTaskCNN(variant=variant, dropout=ckpt['dropout'], use_se=use_se).to(device)
    weights = ckpt['model_state_dict']
    if variant == 'baseline' and _LEGACY_BUCKET_KEYS.issubset(weights):
        weights = {k: v for k, v in weights.items() if k not in _LEGACY_BUCKET_KEYS}
    model.load_state_dict(weights, strict=True)
    model.eval()
    return model, ckpt
