"""Propagon Link: a link-level simulator for NR and 6G on Propagon channels.

Powered by JuliaSpace LLC.

Propagon Link has its own version line (``propagon.link.__version__``), separate from the
channel model's. Link 1.0 is the NR physical layer in five modules; this release holds
modules 1 and 2.

Module 1, modulation and OFDM:

* :mod:`~propagon.link.numerology` - numerologies, frame structure, CP lengths and carriers
  (TS 38.211 Clause 4 and 5.3.1, N_RB from TS 38.104 Clause 5.3.2);
* :mod:`~propagon.link.modulation` - pi/2-BPSK to 1024QAM mapping (TS 38.211 Clause 5.1) and
  exact or max-log soft demapping;
* :mod:`~propagon.link.ofdm` - resource grids, OFDM modulation with WOLA windowing,
  demodulation, PSD and PAPR;
* :mod:`~propagon.link.channel` - any Propagon channel per resource element or sample by
  sample (Doppler ICI, ISI), AWGN;
* :mod:`~propagon.link.equalizer` - ZF and MMSE per resource element;
* :mod:`~propagon.link.metrics` - BER, BLER, EVM, exact AWGN and Rayleigh error rates, the
  finite-length normal approximation;
* :func:`run_uncoded` - the whole chain, BER and EVM versus SNR.

Module 2, channel coding (TS 38.212, MCS and TBS from TS 38.214):

* :mod:`~propagon.link.crc` - the six NR CRCs;
* :mod:`~propagon.link.ldpc` - LDPC base graphs 1 and 2 with all 51 lifting sizes, layered
  belief-propagation and min-sum decoding, rate matching with redundancy versions;
* :mod:`~propagon.link.polar` - polar code construction, encoding with PC bits, rate
  matching and CRC-aided successive-cancellation list decoding;
* :mod:`~propagon.link.control` - DCI and UCI coding chains, small block codes for 1 to 11 bits;
* :mod:`~propagon.link.sch` - MCS tables, TBS, the DL-SCH / UL-SCH chain with HARQ combining;
* :func:`run_coded` - LDPC-coded link, BLER and throughput versus SNR.
"""
__version__ = "0.2.0"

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
from .control import (  # noqa: F401
                         dci_code,
                         dci_decode,
                         dci_encode,
                         resolve_placeholders,
                         small_block_pattern,
                         uci_decode,
                         uci_encode,
                         uci_layout,
)
from .crc import POLYNOMIALS as CRC_POLYNOMIALS  # noqa: F401
from .crc import crc_attach, crc_check, crc_length, crc_parity  # noqa: F401
from .equalizer import equalize  # noqa: F401
from .ldpc import (  # noqa: F401
                         LDPCResult,
                         ldpc_decode,
                         ldpc_encode,
                         ldpc_k0,
                         ldpc_rate_match,
                         ldpc_rate_recover,
                         ldpc_segmentation,
                         lifting_sizes,
                         parity_check_matrix,
)
from .metrics import (  # noqa: F401
                         ber,
                         ber_awgn,
                         ber_rayleigh,
                         bi_awgn_capacity,
                         bler,
                         bler_normal_approx,
                         evm,
                         ser_awgn,
)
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
from .polar import (  # noqa: F401
                         PolarCode,
                         polar_code,
                         polar_decode,
                         polar_encode,
                         polar_rate_match,
                         polar_rate_recover,
                         select_path,
)
from .sch import (  # noqa: F401
                         SCHLayout,
                         SCHResult,
                         base_graph,
                         lbrm_prb,
                         mcs,
                         mcs_table,
                         sch_decode,
                         sch_encode,
                         sch_layout,
                         tbs_lbrm,
                         transport_block_size,
)
from .sim import CodedLinkResult, LinkResult, run_coded, run_uncoded  # noqa: F401
