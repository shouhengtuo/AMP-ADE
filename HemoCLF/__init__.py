

import os

ARCH_VERSION = 2


DEFAULT_CHECKPOINT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                      "checkpoints")

__all__ = ["ARCH_VERSION", "DEFAULT_CHECKPOINT_DIR"]