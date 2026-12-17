"""AI-native channel modelling (Propagon 3.0).

Module 1: datasets for the AI/ML use cases of 3GPP TR 38.843 (CSI feedback,
beam management, positioning), built with the evaluation assumptions of its
Tables 6.2.1-1, 6.3.1-1 and 6.4.1-1. See :mod:`propagon.ai.datasets`.
"""
from .datasets import (  # noqa: F401
    Dataset,
    beam_dataset,
    beam_metrics,
    csi_dataset,
    dft_beams,
    inf_trp_positions,
    load_dataset,
    positioning_dataset,
    sgcs,
    trajectory,
)
