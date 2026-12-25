"""Model hub: every trained model that ships with Propagon, with a model card.

A *model card* says what a model is for, what it was trained on, where it is
valid, how accurate it is and where it fails.  The cards are stored in
``propagon/data/model_cards.json``, written by ``tools/build_model_cards.py``,
which runs the full evaluation of each model.  Each card also stores a short
*check*: a small evaluation with fixed seeds whose value the hub can reproduce
on any machine (:func:`verify`), together with the SHA-256 of the weight file.

Typical use::

    from propagon.ai import hub
    hub.models()                       # list of cards
    card = hub.card("neural-radio-map")
    print(card.markdown())
    model = hub.load("neural-radio-map")
    hub.verify("neural-radio-map")     # file hash + reproduced check value

Your own models can be packed with their card into one file with
:func:`save_model` and read back with :func:`load_file`; :func:`register` adds a
folder of such files to the hub.  :func:`fetch` downloads a model listed in a
remote index (by default the Propagon website's ``/models/index.json``) and
checks its SHA-256 before it is used.
"""
from __future__ import annotations

import hashlib
import json
import time
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
CARDS_FILE = ROOT / "data" / "model_cards.json"
REMOTE_INDEX = "https://propagon.github.io/models/index.json"
CACHE = Path.home() / ".cache" / "propagon" / "models"

__all__ = ["ModelCard", "models", "card", "load", "verify", "verify_all", "table", "save_model",
           "load_file", "register", "fetch", "index", "sha256", "SPECS"]


# --------------------------------------------------------------------------- #
# Model card
# --------------------------------------------------------------------------- #
@dataclass
class ModelCard:
    """Description of one trained model.  ``metrics`` is a list of
    ``{"name", "value", "unit", "data", "reference"}`` rows (``reference`` is the
    value of the classical method or of 3GPP companies, when there is one)."""
    id: str
    name: str
    task: str
    summary: str
    file: str
    introduced: str
    loader: str
    inputs: str = ""
    outputs: str = ""
    training: dict = field(default_factory=dict)
    valid: dict = field(default_factory=dict)
    metrics: list = field(default_factory=list)
    limits: list = field(default_factory=list)
    uses: list = field(default_factory=list)
    parameters: int = 0
    size_bytes: int = 0
    sha256: str = ""
    check: dict = field(default_factory=dict)
    benchmarks: list = field(default_factory=list)
    license: str = "Apache-2.0, as Propagon"
    docs: str = ""
    source: str = "builtin"

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "ModelCard":
        keys = cls.__dataclass_fields__
        return cls(**{k: v for k, v in d.items() if k in keys})

    def path(self) -> Path:
        p = Path(self.file)
        return p if p.is_absolute() else ROOT / p

    def markdown(self) -> str:
        """The card as Markdown."""
        out = [f"# {self.name} (`{self.id}`)", "", self.summary, "",
               f"- **Task:** {self.task}", f"- **Since:** Propagon {self.introduced}",
               f"- **Load:** `propagon.ai.hub.load(\"{self.id}\")` ({self.loader})",
               f"- **Weights:** `{self.file}`, {self.size_bytes / 1e3:.0f} kB, {self.parameters:,} parameters",
               f"- **SHA-256:** `{self.sha256}`", f"- **Licence:** {self.license}"]
        if self.inputs:
            out.append(f"- **Inputs:** {self.inputs}")
        if self.outputs:
            out.append(f"- **Outputs:** {self.outputs}")
        if self.training:
            out += ["", "## Training data", ""] + [f"- **{k}:** {_fmt(v)}" for k, v in self.training.items()]
        if self.valid:
            out += ["", "## Valid range", ""] + [f"- **{k}:** {_fmt(v)}" for k, v in self.valid.items()]
        if self.metrics:
            out += ["", "## Accuracy", "", "| Metric | Value | Reference | Test data |", "|---|---|---|---|"]
            for m in self.metrics:
                ref = "" if m.get("reference") is None else f"{_num(m['reference'])} {m.get('reference_name', '')}"
                out.append(f"| {m['name']} | {_num(m['value'])} {m.get('unit', '')} | {ref.strip()} | {m.get('data', '')} |")
        if self.benchmarks:
            out += ["", "## Benchmarks (propagon.benchmarks)", "", "| Task | Split | Score | Rank | Best method |", "|---|---|---|---|---|"]
            for b in self.benchmarks:
                out.append(f"| {b['task']} ({b['method']}) | {b['split']} | {_num(b['value'])} {b.get('unit', '')} | "
                           f"{b['rank']} of {b['of']} | {b['best']} ({_num(b['best_value'])}) |")
        if self.limits:
            out += ["", "## Limits", ""] + [f"- {x}" for x in self.limits]
        if self.uses:
            out += ["", "## Intended uses", ""] + [f"- {x}" for x in self.uses]
        if self.check:
            out += ["", "## Reproducible check", "",
                    f"{self.check.get('what', '')}: {_num(self.check.get('value'))} "
                    f"(tolerance {self.check.get('tolerance')}). Run `hub.verify(\"{self.id}\")`."]
        return "\n".join(out) + "\n"


def _num(v):
    if isinstance(v, float):
        return f"{v:.3g}" if abs(v) < 1e4 else f"{v:,.0f}"
    return str(v)


def _fmt(v):
    if isinstance(v, (list, tuple)):
        return ", ".join(_num(x) for x in v)
    return _num(v)


def sha256(path) -> str:
    """SHA-256 of a file, hex."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# --------------------------------------------------------------------------- #
# Built-in models: how to load them and how to check them
# --------------------------------------------------------------------------- #
def _statistics(path=None):
    from .generative import ConditionalDiffusion, StatisticsModel, statistics_model
    return StatisticsModel(ConditionalDiffusion.load(path)) if path else statistics_model()


def _link(path=None):
    from .generative import ConditionalDiffusion, LinkModel, link_model
    return LinkModel(ConditionalDiffusion.load(path)) if path else link_model()


def _radiomap(path=None):
    from .radiomap import neural_radio_map
    return neural_radio_map(path)


def _csi(key):
    def f(path=None):
        from .csi import csi_models
        return csi_models(path)[key]
    return f


def _rx(scheme):
    def f(path=None):
        from ..link.neural import NeuralReceiver, load_receiver
        return NeuralReceiver.load(path) if path else load_receiver(scheme)
    return f


def _check_statistics(model, n=400):
    from .generative import validate_statistics
    v = validate_statistics(model, "UMa", 30.0, n=n, seed=7)
    return float(np.median([r["ks"] for r in v.values()]))


def _check_link(model, n=400):
    from .generative import link_training_data, ks_distance, STATES
    X, C = link_training_data(scenarios=("UMa",), fcs_ghz=(30.0,), n=n, seed=11)
    G = model.model.sample(C, 5)                    # same conditions as the generator's links
    state = np.argmax(C[:, 6:6 + len(STATES)], 1)
    ks = [ks_distance(G[state == k, j], X[state == k, j])
          for k in range(len(STATES)) if (state == k).sum() >= 20 for j in range(X.shape[1])]
    return float(np.median(ks))


def _check_radiomap(model, n=1):
    from .radiomap import evaluate
    return float(evaluate(model, n_maps=n, seed=100_000)["rmse_los_db"])


_CSI_DATA = {}


def _csi_eval_data(n=150, seed=777):
    key = ("comp", n, seed)
    if key not in _CSI_DATA:
        from . import csi_dataset
        from .csi import layer1
        _CSI_DATA[key] = layer1(csi_dataset(n, seed=seed)).astype(np.complex64)
    return _CSI_DATA[key]


def _check_compressor(model, n=150):
    from .csi import sgcs_subband
    w = _csi_eval_data(n)
    return float(np.mean(sgcs_subband(model(w), w)))


def _check_predictor(model, n=40):
    from . import csi_dataset
    from .csi import prediction_windows, score_prediction
    P, F = prediction_windows(csi_dataset(n, purpose="prediction", speed_kmh=30.0, seed=778))
    return float(score_prediction(model(P), F)["sgcs"])


def _check_receiver(model, n=8):
    from ..link.neural import evaluate_receivers
    r = evaluate_receivers(model, n=n, speed=120 / 3.6, snr_db=12.0, receivers=("neural",), rng=3)
    return float(r["neural"]["bmd_rate"])


@dataclass
class Spec:
    id: str
    load: Callable
    check: Callable
    what: str
    tolerance: float


SPECS = {
    "channel-statistics-diffusion": Spec("channel-statistics-diffusion",
                                         _statistics,
                                         _check_statistics, "median KS distance to a fresh generator drop, UMa 30 GHz, 400 users", 0.02),
    "channel-link-diffusion": Spec("channel-link-diffusion",
                                   _link,
                                   _check_link, "median KS distance to generator links, UMa 30 GHz, 400 links", 0.02),
    "neural-radio-map": Spec("neural-radio-map",
                             _radiomap,
                             _check_radiomap, "LOS RMSE against the ray tracer on one unseen city (dB)", 0.05),
    "csi-compressor-80": Spec("csi-compressor-80", _csi("X"), _check_compressor,
                              "mean SGCS on 150 unseen users", 0.002),
    "csi-compressor-129": Spec("csi-compressor-129", _csi("Y"), _check_compressor,
                               "mean SGCS on 150 unseen users", 0.002),
    "csi-compressor-234": Spec("csi-compressor-234", _csi("Z"), _check_compressor,
                               "mean SGCS on 150 unseen users", 0.002),
    "csi-predictor": Spec("csi-predictor", _csi("predictor"), _check_predictor,
                          "SGCS of the next report at 30 km/h, 40 unseen users", 0.002),
    "neural-receiver-qpsk": Spec("neural-receiver-qpsk", _rx("qpsk"), _check_receiver,
                                 "BMD rate on 8 TDL-A slots, 120 km/h, 12 dB", 0.002),
    "neural-receiver-16qam": Spec("neural-receiver-16qam", _rx("16qam"), _check_receiver,
                                  "BMD rate on 8 TDL-A slots, 120 km/h, 12 dB", 0.002),
    "neural-receiver-64qam": Spec("neural-receiver-64qam", _rx("64qam"), _check_receiver,
                                  "BMD rate on 8 TDL-A slots, 120 km/h, 12 dB", 0.002),
}

_EXTRA: dict[str, tuple[ModelCard, Callable]] = {}


def _builtin_cards() -> dict:
    if not CARDS_FILE.exists():
        return {}
    d = json.loads(CARDS_FILE.read_text(encoding="utf-8"))
    return {c["id"]: ModelCard.from_dict(c) for c in d["models"]}


def models(task: str | None = None) -> list:
    """All model cards, built-in first, optionally only one ``task``
    (``"channel"``, ``"radio map"``, ``"CSI"``, ``"receiver"``)."""
    cards = list(_builtin_cards().values()) + [c for c, _ in _EXTRA.values()]
    return [c for c in cards if task is None or c.task.lower() == task.lower()]


def card(model_id: str) -> ModelCard:
    """The card of one model."""
    if model_id in _EXTRA:
        return _EXTRA[model_id][0]
    cards = _builtin_cards()
    if model_id not in cards:
        raise KeyError(f"unknown model {model_id!r}; known: {', '.join(c.id for c in models())}")
    return cards[model_id]


def load(model_id: str, check_hash: bool = True):
    """Load a model, ready to use.  With ``check_hash`` the weight file must
    match the SHA-256 on its card."""
    c = card(model_id)
    if model_id in _EXTRA:                          # load_file checks the payload's hash
        return _EXTRA[model_id][1]()
    if check_hash and c.sha256 and sha256(c.path()) != c.sha256:
        raise ValueError(f"{c.file} does not match the SHA-256 on the card of {model_id}")
    return SPECS[model_id].load(None)


def run_check(model_id: str, model=None) -> float:
    """Value of the card's check for ``model`` (default: the hub's copy)."""
    spec = SPECS[model_id]
    return spec.check(load(model_id) if model is None else model)


def verify(model_id: str) -> dict:
    """Check one built-in model: its file hash and its check value against the
    card.  Returns ``{"id", "hash_ok", "value", "expected", "ok", "seconds"}``."""
    c = card(model_id)
    t = time.time()
    if model_id in _EXTRA:
        try:
            load_file(c.path())
            hash_ok = True
        except ValueError:
            hash_ok = False
    else:
        hash_ok = sha256(c.path()) == c.sha256
    out = dict(id=model_id, hash_ok=hash_ok, expected=c.check.get("value"))
    if model_id in SPECS:
        v = run_check(model_id, SPECS[model_id].load(None))
        out.update(value=v, ok=bool(hash_ok and abs(v - c.check["value"]) <= c.check["tolerance"]))
    else:
        out.update(value=None, ok=hash_ok)
    out["seconds"] = time.time() - t
    return out


def verify_all(skip=()) -> list:
    """:func:`verify` for every built-in model (several minutes in all)."""
    return [verify(c.id) for c in models() if c.source == "builtin" and c.id not in skip]


def table(cards=None) -> str:
    """One Markdown line per model: id, task, headline metric, size."""
    cards = models() if cards is None else cards
    rows = ["| Model | Task | Headline result | Size | Since |", "|---|---|---|---|---|"]
    for c in cards:
        m = c.metrics[0] if c.metrics else {}
        head = f"{m.get('name', '')}: {_num(m.get('value', ''))} {m.get('unit', '')}".strip(": ")
        rows.append(f"| `{c.id}` | {c.task} | {head} | {c.size_bytes / 1e3:.0f} kB | {c.introduced} |")
    return "\n".join(rows) + "\n"


# --------------------------------------------------------------------------- #
# Your own models
# --------------------------------------------------------------------------- #
def save_model(path, model_card: ModelCard | dict, payload: dict) -> ModelCard:
    """Pack a model and its card into one JSON file.  ``payload`` is the
    model's own ``to_dict()``. Its ``kind`` (or ``format``) names the class of
    Propagon that reads it, e.g. ``"propagon.ai.csi.CSIPredictor"``.
    The card's ``sha256`` is the hash of the payload."""
    c = ModelCard.from_dict(model_card) if isinstance(model_card, dict) else model_card
    body = json.dumps(payload, sort_keys=True).encode()
    c.sha256 = hashlib.sha256(body).hexdigest()
    c.size_bytes = len(body)
    c.source = "file"
    Path(path).write_text(json.dumps({"format": "propagon-model", "version": 1, "card": c.to_dict(),
                                      "payload": payload}), encoding="utf-8")
    return c


def _from_payload(payload: dict):
    kind = payload.get("kind") or payload.get("format", "")                  # receivers of Propagon Link carry a format
    mod, _, name = kind.rpartition(".")
    aliases = {"propagon.CSICompressor": ("propagon.ai.csi", "CSICompressor"),
               "propagon.CSIPredictor": ("propagon.ai.csi", "CSIPredictor"),
               "propagon.NeuralRadioMap": ("propagon.ai.radiomap", "NeuralRadioMap"),
               "propagon-link-neural-receiver": ("propagon.link.neural", "NeuralReceiver")}
    if kind in aliases:
        mod, name = aliases[kind]
    if not mod.startswith("propagon."):
        raise ValueError(f"payload kind {kind!r} is not a Propagon class")
    cls = getattr(__import__(mod, fromlist=[name]), name)
    return cls.from_dict(payload)


def load_file(path, check_hash: bool = True):
    """Read a file written by :func:`save_model`: returns ``(model, card)``."""
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    if d.get("format") != "propagon-model":
        raise ValueError(f"{path} is not a Propagon model file")
    c = ModelCard.from_dict(d["card"])
    if check_hash and c.sha256:
        h = hashlib.sha256(json.dumps(d["payload"], sort_keys=True).encode()).hexdigest()
        if h != c.sha256:
            raise ValueError(f"{path}: payload does not match the SHA-256 on its card")
    return _from_payload(d["payload"]), c


def register(folder) -> list:
    """Add every model file (``*.json`` from :func:`save_model`) in ``folder``
    to the hub, so :func:`models`, :func:`card` and :func:`load` list them."""
    added = []
    for p in sorted(Path(folder).glob("*.json")):
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if d.get("format") != "propagon-model":
            continue
        c = ModelCard.from_dict(d["card"])
        c.file = str(p.resolve())
        c.source = "file"
        _EXTRA[c.id] = (c, lambda p=p: load_file(p)[0])
        added.append(c.id)
    return added


def fetch(model_id: str, index_url: str = REMOTE_INDEX, cache=CACHE, timeout: float = 30.0):
    """Download a model listed in a remote index (``{"models": [{"id",
    "url", "sha256", ...}]}``, by default the Propagon website's), check its
    SHA-256, cache it and return ``(model, card)``.  Files already in the
    cache are not downloaded again.  Built-in model ids get the weight file of
    that model (useful for a newer copy than the installed one); any other id
    must be a file written by :func:`save_model`."""
    cache = Path(cache)
    cache.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(index_url, timeout=timeout) as r:
        index = json.loads(r.read())
    entry = next((m for m in index["models"] if m["id"] == model_id), None)
    if entry is None:
        raise KeyError(f"{model_id!r} is not in {index_url}")
    dest = cache / Path(urllib.parse.urlparse(entry["url"]).path).name
    if not dest.exists() or sha256(dest) != entry["sha256"]:
        url = urllib.parse.urljoin(index_url, entry["url"])
        with urllib.request.urlopen(url, timeout=timeout) as r:
            data = r.read()
        if hashlib.sha256(data).hexdigest() != entry["sha256"]:
            raise ValueError(f"download of {model_id} does not match its SHA-256")
        dest.write_bytes(data)
    if model_id in SPECS:
        c = ModelCard.from_dict(entry.get("card", card(model_id).to_dict()))
        c.file, c.source = str(dest), "download"
        return SPECS[model_id].load(dest), c
    return load_file(dest)


def index(base_url: str = "") -> dict:
    """The remote index for the built-in models (what the website serves at
    ``/models/index.json``): one entry per model with its card, file name and
    SHA-256.  ``base_url`` is put in front of the file names."""
    out = []
    for c in models():
        if c.source != "builtin":
            continue
        out.append(dict(id=c.id, url=base_url + Path(c.file).name, sha256=c.sha256, size_bytes=c.size_bytes,
                        card=c.to_dict()))
    return dict(format="propagon-model-index", version=1, models=out)
