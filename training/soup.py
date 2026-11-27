"""Weight-average two YOLO models from the same training line (WiSE-FT / model-soup style): a*B + (1-a)*A.

    python -m training.soup weights/paper_v4.pt weights/paper_v7a.pt 0.8 weights/soup_v4_v7a_08.pt

Both models must have the same class list. Averaging a clean model (A) with a model fine-tuned on degraded
pictures (B) kept A's accuracy on clean frames and most of B's robustness (paper, Section 4.4). No training: seconds.
"""
from __future__ import annotations

import copy
import sys

import torch


def soup(a_path: str, b_path: str, alpha: float, out: str) -> None:
    ca = torch.load(a_path, weights_only=False, map_location="cpu")
    cb = torch.load(b_path, weights_only=False, map_location="cpu")
    key = "ema" if cb.get("ema") is not None else "model"
    ma, mb = (ca.get("ema") or ca["model"]), cb[key]
    if ma.names != mb.names:
        raise SystemExit("class lists differ: these models cannot be averaged")
    sa, sb = ma.float().state_dict(), mb.float().state_dict()
    mix = {k: (alpha * sb[k] + (1 - alpha) * sa[k]) if sb[k].is_floating_point() else sb[k] for k in sb}
    m = copy.deepcopy(mb).float()
    m.load_state_dict(mix)
    c = dict(cb)
    c[key] = m.half()
    if key == "ema":
        c["model"] = None
    c.pop("optimizer", None)
    c["train_args"] = dict(cb.get("train_args", {}), name=out.split("/")[-1][:-3])
    torch.save(c, out)
    print("saved", out, "key", key, "classes", len(m.names))


if __name__ == "__main__":
    if len(sys.argv) != 5:
        sys.exit(__doc__)
    soup(sys.argv[1], sys.argv[2], float(sys.argv[3]), sys.argv[4])
