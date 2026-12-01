"""
DEPRECATED location: moved to ``causaliT.evaluation.eval_funs.gradient_gt``.
This module only re-exports it (kept for existing notebooks / scripts).
"""
from .gradient_gt import *  # noqa: F401,F403
from .gradient_gt import __all__  # noqa: F401
from .gradient_gt.probe import MODES, _ckpt_recon_lr  # noqa: F401
