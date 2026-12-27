"""Compatibility shims for PyTorch 2.6+, torchvision 0.18+, and Python 3.12.

Fixes the 3 real crashes that break BasicSR, Real-ESRGAN, NAFNet, and Restormer
in modern Google Colab L4 and local RTX environments:
  1. ModuleNotFoundError: No module named 'torchvision.transforms.functional_tensor'
     -> aliases torchvision.transforms.functional._rgb_to_grayscale
  2. torch.load(..., weights_only=True) default in PyTorch 2.6+ breaking legacy .pth checkpoints
     -> safely defaults weights_only=False when loading trusted restoration checkpoints
  3. Removed numpy aliases (np.float, np.int, np.bool, np.object) in NumPy 1.24+/2.x
"""

from __future__ import annotations

import sys
import types


def apply_all_patches() -> list[str]:
    applied: list[str] = []

    # 1) torchvision.transforms.functional_tensor shim (torchvision >= 0.18)
    try:
        import torchvision.transforms.functional_tensor  # noqa: F401
    except ModuleNotFoundError:
        try:
            import torchvision.transforms.functional as tv_f

            mod = types.ModuleType("torchvision.transforms.functional_tensor")
            mod.rgb_to_grayscale = getattr(tv_f, "rgb_to_grayscale")
            sys.modules["torchvision.transforms.functional_tensor"] = mod
            applied.append("torchvision.transforms.functional_tensor shim")
        except Exception:
            pass

    # 2) NumPy deprecated alias shim (NumPy 2.x)
    try:
        import numpy as np

        patched_np = False
        for attr, target in (("float", float), ("int", int), ("bool", bool), ("complex", complex), ("object", object)):
            if not hasattr(np, attr):
                setattr(np, attr, target)
                patched_np = True
        if patched_np:
            applied.append("numpy 2.x legacy scalar aliases")
    except Exception:
        pass

    # 3) PyTorch 2.6+ torch.load weights_only=False compatibility for legacy .pth checkpoints
    try:
        import torch

        if not getattr(torch.load, "_hibrit_patched", False):
            orig_load = torch.load

            def _compat_load(*args, **kwargs):
                kwargs.setdefault("weights_only", False)
                return orig_load(*args, **kwargs)

            _compat_load._hibrit_patched = True  # type: ignore[attr-defined]
            torch.load = _compat_load
            applied.append("torch.load weights_only=False compat")
    except Exception:
        pass

    return applied


if __name__ == "__main__":
    print("Applied patches:", apply_all_patches())
