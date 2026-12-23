"""Hardware in the loop: Propagon channels for real radios and real 5G
software (7.0).

* :class:`ChannelEmulator`: a stream of IQ samples through any Propagon
  channel, in real time where the computer is fast enough;
* :mod:`~propagon.hil.radio`: software radios, recordings, the network radio of
  the open 5G stacks, and hardware through SoapySDR, all used the same way;
* :mod:`~propagon.hil.loop`: the emulator as a box between two radios;
* :mod:`~propagon.hil.stacks`: a channel between the gNB and the UE of
  OpenAirInterface and srsRAN;
* :mod:`~propagon.hil.listener`: Propagon's receivers, classical and trained,
  on the signals of a running stack;
* :mod:`~propagon.hil.deploy`: trained receivers as C code and ONNX files;
* :mod:`~propagon.hil.testmodels`: the test models and reference channels of
  3GPP as waveforms, and the quality of a received one;
* :mod:`~propagon.hil.ota`: measuring a channel with radios, and test
  waveforms over the air;
* :mod:`~propagon.hil.chamber`: a phone in a ring of probe antennas
  (TS 38.151);
* :mod:`~propagon.hil.files`: recordings and playback files for signal
  generators and channel emulators.

``python -m propagon.hil`` starts the most common of them from the command
line.
"""
from .chamber import Chamber, ChamberCheck, RaySource  # noqa: F401
from .deploy import NativeReceiver, export_c, export_onnx  # noqa: F401
from .emulator import ChannelEmulator, FadingSource, PlaybackSource, StaticSource, as_source  # noqa: F401
from .files import Recording, load_iq, save_iq, save_taps  # noqa: F401
from .listener import Block, DataChannel, Listener  # noqa: F401
from .loop import BoxReport, EmulatorBox, LiveRadio, speed_test  # noqa: F401
from .ota import Sounder, Sounding, play_and_measure  # noqa: F401
from .radio import FileRadio, LoopbackRadio, Radio, SoapyRadio, ZmqRadio, find_radios  # noqa: F401
from .stacks import BridgeStats, RfsimBridge, ZmqBridge  # noqa: F401
from .testmodels import (Part, Quality, TestWaveform, measure, reference_channel, reference_channels,  # noqa: F401
                         test_model, test_models)
