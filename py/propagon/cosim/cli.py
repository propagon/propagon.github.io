"""The command ``propagon cosim``: the parts for other simulators, and runs
together with them.

    propagon cosim ns3 ~/ns-3.49
    propagon cosim omnetpp ~/simulations
    propagon cosim cpp ~/my-simulator
    propagon cosim run street.py -- ./ns3 run my-simulation
    propagon cosim run street.py --port 5005
"""
from __future__ import annotations

import runpy
import sys
from pathlib import Path

from .connectors import write_cpp_client, write_ns3_module, write_omnetpp_project
from .server import CoSimulation

__all__ = ["add_parser", "load", "run"]

_NEXT = {"ns3": """Written to {to}
In the folder of ns-3:
    ./ns3 configure --enable-examples
    ./ns3 build""",
         "omnetpp": """Written to {to}
In that folder, after the setenv scripts of OMNeT++ and INET:
    make""",
         "cpp": """Written to {to}
In that folder:
    c++ -std=c++17 -O2 example.cc -o example"""}
_WRITE = {"ns3": write_ns3_module, "omnetpp": write_omnetpp_project, "cpp": write_cpp_client}


def add_parser(sub):
    """Add ``cosim`` to the commands of ``propagon``."""
    p = sub.add_parser("cosim", help="run together with ns-3, OMNeT++ or another simulator",
                       description="Propagon together with another simulator: it gives it channels and a 5G network.")
    do = p.add_subparsers(dest="do", metavar="{ns3,omnetpp,cpp,run}")
    x = do.add_parser("ns3", help="write Propagon's module into the folder of ns-3")
    x.add_argument("folder", help="the folder of ns-3, with src and contrib")
    x = do.add_parser("omnetpp", help="write Propagon's project for OMNeT++ and INET into a folder")
    x.add_argument("folder", nargs="?", default=".")
    x = do.add_parser("cpp", help="write the client for a simulator of your own in C++ into a folder")
    x.add_argument("folder", nargs="?", default=".")
    x = do.add_parser("run", help="start a simulator together with Propagon, or wait for one",
                      usage="propagon cosim run [-h] [--port PORT] FILE.py [-- COMMAND ...]", description=
                      "Start a simulator together with Propagon: COMMAND is what starts it. Without a command, wait "
                      "for one that is started by hand, for example in a debugger.")
    x.add_argument("setup", metavar="FILE.py",
                   help="Python file that sets 'cosim' to a CoSimulation, or 'channel', 'network' or both")
    x.add_argument("--port", type=int, default=0, help="without a command: wait at this port, by default a free one")
    p.set_defaults(help_of=p)
    return p


def load(setup) -> CoSimulation:
    """The co-simulation that a Python file describes: its ``cosim``, or one
    with its ``channel``, ``network`` and ``flows``."""
    found = runpy.run_path(str(setup))
    if "cosim" in found:
        return found["cosim"]
    parts = {k: found[k] for k in ("channel", "network", "flows") if k in found}
    if not {"channel", "network"} & set(parts):
        raise ValueError(f"{setup} sets neither cosim nor channel nor network")
    return CoSimulation(**parts)


def run(a, command=()) -> int:
    """Do what the arguments of :func:`add_parser` say; ``command`` starts
    the other simulator. Returns the exit code."""
    if a.do is None:
        a.help_of.print_help()
        return 2
    try:
        if a.do != "run":
            print(_NEXT[a.do].format(to=_WRITE[a.do](Path(a.folder).expanduser())))
            return 0
        cosim = load(a.setup)
        if command:
            r = cosim.run(command, echo=True)
        else:
            r = cosim.serve(f"127.0.0.1:{a.port}", ready=lambda at: print(
                f"Start the other simulator with PROPAGON_COSIM={at}", file=sys.stderr, flush=True))
    except KeyboardInterrupt:
        return 130
    except (OSError, RuntimeError, ValueError) as x:
        print(f"propagon cosim: {x}", file=sys.stderr)
        return 1
    what = {"gains": "for path gains", "rays": "for rays", "steps": "to go on with the network",
            "states": "for the state of the phones"}
    asked = ", ".join(f"{n:,} times {what[k]}" for k, n in r.asked.items())
    print(f"{r.program or 'The simulator'} asked Propagon {asked or 'nothing'}; "
          f"{r.seconds['propagon']:.1f} s of {r.seconds['all']:.1f} s were Propagon's", file=sys.stderr)
    return 0
