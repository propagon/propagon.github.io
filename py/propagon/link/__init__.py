"""Propagon Link: a link-level simulator for NR and 6G on Propagon channels.

Powered by JuliaSpace LLC.

Propagon Link has its own version line (``propagon.link.__version__``), separate from the
channel model's. Link 1.0 is the NR physical layer in five modules; this release holds
module 1, modulation and OFDM:

* :mod:`~propagon.link.numerology` - numerologies, frame structure, CP lengths and carriers
  (TS 38.211 Clause 4 and 5.3.1, N_RB from TS 38.104 Clause 5.3.2);
* :mod:`~propagon.link.modulation` - pi/2-BPSK to 1024QAM mapping (TS 38.211 Clause 5.1) and
  exact or max-log soft demapping;
* :mod:`~propagon.link.ofdm` - resource grids, OFDM modulation with WOLA windowing,
  demodulation, PSD and PAPR;
* :mod:`~propagon.link.channel` - any Propagon channel per resource element or sample by
  sample (Doppler ICI, ISI), AWGN;
* :mod:`~propagon.link.equalizer` - ZF and MMSE per resource element;
* :mod:`~propagon.link.metrics` - BER, EVM, exact AWGN and Rayleigh error rates;
* :func:`run_uncoded` - the whole chain, BER and EVM versus SNR.
"""
__version__ = "0.1.0"

from .channel import (  # noqa: F401
                         apply_channel_freq,
                         apply_channel_time,
                         awgn,
                         channel_times,
                         ebno_to_snr,
                         frequency_channel,
                         snr_to_n0,
                         time_taps,
)
from .equalizer import equalize  # noqa: F401
from .metrics import ber, ber_awgn, ber_rayleigh, evm, ser_awgn  # noqa: F401
from .modulation import (  # noqa: F401
                         BITS,
                         axis_levels,
                         bits_per_symbol,
                         constellation,
                         demodulate,
                         hard_decision,
                         modulate,
                         random_bits,
)
from .numerology import (  # noqa: F401
                         KAPPA,
                         NUMEROLOGIES,
                         T_C,
                         Carrier,
                         bandwidth_table,
                         mu_from_scs,
                         n_rb,
)
from .ofdm import (  # noqa: F401
                         ofdm_demodulate,
                         ofdm_modulate,
                         papr_ccdf,
                         psd,
                         resource_grid,
)
from .sim import LinkResult, run_uncoded  # noqa: F401
