"""
pipeline/stgcn_model.py — vendored STGCN++ classifier.

Equivalent to the training repo's `model.py` but uses our local graph layout
(no config conflict with the skeleton extraction step1/2 modules).

Input  shape: (N, M=1, T, V=19, C=3)
Output shape: (N, num_classes=2)
"""
import torch.nn as nn
from mmaction.models import STGCN

from .config import H36M_19NODE_GRAPH_LAYOUT


class STGCNPlusPlusClassifier(nn.Module):
    """STGCN++ backbone → global pool over (M, T', V') → linear classifier.

    backbone 출력 채널 = base_channels * (ch_ratio ** num_inflate_stages).
        base=64, ch_ratio=2, inflate_stages=[5,8] → 64 * 2 * 2 = 256
    """
    def __init__(self, num_classes=2, in_channels=3,
                 base_channels=64, num_stages=10, ch_ratio=2,
                 inflate_stages=(5, 8), down_stages=(5, 8),
                 dropout=0.0):
        super().__init__()
        self.backbone = STGCN(
            graph_cfg=dict(layout=H36M_19NODE_GRAPH_LAYOUT, mode="spatial"),
            in_channels=in_channels,
            base_channels=base_channels,
            num_stages=num_stages,
            ch_ratio=ch_ratio,
            inflate_stages=list(inflate_stages),
            down_stages=list(down_stages),
            num_person=1,
            data_bn_type="VC",
            # STGCN++ kwargs
            gcn_adaptive="init", gcn_with_res=True, tcn_type="mstcn",
        )
        out_channels = base_channels * (ch_ratio ** len(inflate_stages))
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.fc = nn.Linear(out_channels, num_classes)

    def forward(self, x):
        feat = self.backbone(x)              # (N, M, C', T', V')
        feat = feat.mean(dim=(1, 3, 4))      # (N, C')
        feat = self.dropout(feat)
        return self.fc(feat)
