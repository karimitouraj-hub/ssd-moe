"""Limit CPU parallelism on the shared workstation."""

import os

import torch

os.environ.setdefault("RAYON_NUM_THREADS", "4")
torch.set_num_threads(min(4, torch.get_num_threads()))
