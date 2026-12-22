"""AI-native channel modelling (Propagon 3.0).

Module 1: datasets for the AI/ML use cases of 3GPP TR 38.843 (CSI feedback,
beam management, positioning), built with the evaluation assumptions of its
Tables 6.2.1-1, 6.3.1-1 and 6.4.1-1. See :mod:`propagon.ai.datasets`.

Module 2: a differentiable channel in PyTorch (gradients with respect to
positions, materials and arrays) and inverse problems built on it. See
:mod:`propagon.ai.diff` (needs the ``torch`` extra; imported lazily).

Module 3: generative channel models, a conditional diffusion model in NumPy with
bundled models of TR 38.901 network and link statistics. See
:mod:`propagon.ai.generative`.

Module 4 (v2.18): neural radio maps, a convolutional network that predicts the
path gain on a ground grid from a building map in a fraction of a second,
trained on the ray tracer. See :mod:`propagon.ai.radiomap`.

Module 5 (v2.24): CSI compression and CSI prediction (TR 38.843), with the
enhanced Type II codebook, nearest-CSI and Wiener benchmarks and bundled
models. See :mod:`propagon.ai.csi`.

Module 6 (v2.23): learned calibration, model parameters and wall materials fitted to
measurements by gradient descent or Hamiltonian Monte Carlo, with their
uncertainty. See :mod:`propagon.ai.calibration` and :mod:`propagon.ai.bayes`.

Model hub (v3.0): every trained model that ships with Propagon, each with a
model card (training data, valid range, accuracy, limits, file hash) and a check
that reproduces the card's value. See :mod:`propagon.ai.hub`.
"""
from .bayes import LogNormal, Normal, Posterior, Problem, Uniform  # noqa: F401
from .bayes import fit as fit_posterior  # noqa: F401
from .calibration import (  # noqa: F401
    glass_wall_measurements,
    infer_materials,
    infer_pathloss,
    infer_reflections,
    infer_table,
    reflection_loss_db,
)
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
from .diff import (  # noqa: F401
    DiffChannel,
    calibrate_materials,
    delay_profile,
    element_3gpp,
    fresnel,
    locate,
    permittivity,
)
from .generative import (  # noqa: F401
    ConditionalDiffusion,
    LinkModel,
    StatisticsModel,
    ks_distance,
    link_model,
    link_training_data,
    statistics_model,
    statistics_training_data,
    validate_statistics,
)
from .radiomap import (  # noqa: F401
    NeuralRadioMap,
    evaluate as evaluate_radio_map,
    map_features,
    neural_radio_map,
    radio_map_training_data,
    random_city,
    train_network,
)
from . import csi  # noqa: F401
from .csi import (  # noqa: F401
    CSICompressor,
    CSIPredictor,
    csi_models,
    etype2,
)
from . import hub  # noqa: F401,E402
