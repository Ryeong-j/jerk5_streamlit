"""
pipeline/classifier.py — 5-fold STGCN++ ensemble for snatch/clean_jerk classification.

Loads 5 fold checkpoints for the chosen lift type, runs each model on the
(1, M=1, T=target_T, V=19, C=3) input, averages softmax probabilities,
returns argmax + confidence.
"""
import os
import numpy as np
import torch
import torch.nn.functional as F

from .config import (
    LIFT_CONFIG, N_FOLDS, LABEL_NAMES,
    CHECKPOINTS_DIR, DEVICE,
)
from .stgcn_model import STGCNPlusPlusClassifier
from .barbell_align import apply_length_policy_stretch


def _load_fold_model(ckpt_path, device):
    """Load a single fold STGCN++ checkpoint."""
    model = STGCNPlusPlusClassifier(num_classes=2, in_channels=3)
    state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = state["model"] if "model" in state else state
    model.load_state_dict(sd, strict=True)
    model.to(device).eval()
    return model


def classify(skeleton_with_barbell, lift_type, device=None,
             checkpoints_dir=None, progress_cb=None):
    """
    Run 5-fold ensemble inference.

    Args:
        skeleton_with_barbell: (1, 3, T, 19, 1)  output of barbell merge stage
                                (root-relative meters; C=3 = x, y, z)
        lift_type: 'snatch' | 'clean_jerk'
        device: 'cuda' | 'cpu' (default: config.DEVICE)
        checkpoints_dir: where stgcnpp_19node_C3_*_fold{k}_best.pth are
        progress_cb: optional callback(curr_fold, n_folds)

    Returns:
        result dict {
            'lift_type': str,
            'verdict_label': 'success' | 'fail',
            'verdict_idx': 0 | 1,
            'prob_fail': float,
            'prob_success': float,
            'fold_probs': list of (prob_fail, prob_success) per fold,
        }
    """
    assert lift_type in LIFT_CONFIG, f"unknown lift {lift_type!r}"
    cfg = LIFT_CONFIG[lift_type]
    target_T = cfg["target_T"]
    ckpt_pattern = cfg["ckpt_pattern"]

    device = device or DEVICE
    checkpoints_dir = checkpoints_dir or CHECKPOINTS_DIR

    # ---- prepare input ----
    # skeleton_with_barbell shape: (1, 3, T, 19, 1)
    assert skeleton_with_barbell.ndim == 5 and skeleton_with_barbell.shape[3] == 19, (
        f"expected (1, 3, T, 19, 1), got {skeleton_with_barbell.shape}"
    )
    arr = skeleton_with_barbell[0]                                 # (3, T, 19, 1)
    arr = apply_length_policy_stretch(arr, target_T)               # (3, target_T, 19, 1)
    arr = np.transpose(arr, (3, 1, 2, 0))                          # (M=1, target_T, V=19, C=3)
    x = torch.from_numpy(arr.copy()).float().unsqueeze(0)          # (N=1, M=1, T, V, C)
    x = x.to(device)

    # ---- 5-fold ensemble ----
    fold_probs = []
    with torch.no_grad():
        for k in range(N_FOLDS):
            if progress_cb is not None:
                progress_cb(k, N_FOLDS)
            ckpt_path = os.path.join(checkpoints_dir, ckpt_pattern.format(k=k))
            if not os.path.exists(ckpt_path):
                raise FileNotFoundError(f"missing fold ckpt: {ckpt_path}")
            model = _load_fold_model(ckpt_path, device)
            logits = model(x)                                       # (1, 2)
            probs = F.softmax(logits, dim=1)[0].cpu().numpy()       # (2,)
            fold_probs.append(probs)
            # free GPU memory
            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    if progress_cb is not None:
        progress_cb(N_FOLDS, N_FOLDS)

    # ---- aggregate (mean softmax → argmax) ----
    fold_probs = np.stack(fold_probs, axis=0)                       # (5, 2)
    mean_probs = fold_probs.mean(axis=0)                            # (2,)
    verdict_idx = int(np.argmax(mean_probs))

    return {
        "lift_type": lift_type,
        "verdict_label": LABEL_NAMES[verdict_idx],
        "verdict_idx": verdict_idx,
        "prob_fail": float(mean_probs[0]),
        "prob_success": float(mean_probs[1]),
        "fold_probs": [(float(p[0]), float(p[1])) for p in fold_probs],
    }
