"""PDK and topology variants of the same coupled three-lane TX/RX benchmark."""
from dataclasses import dataclass, replace
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from experiments.run_phase_feedback import CODES, curve, d, suite
from experiments.serdes_phase_measure import GUARD_BITS, LANES, PRIMARY_RX, PacketStream, assess
from coupled_link import lane_body


ROOT = Path(__file__).resolve().parents[1]
SKY_MODEL = ROOT / "adc_driver/models/sky130_1v8_tt.spice"
TOPOLOGIES = ("base", "deeper", "split")
PROCESSES = ("sky130", "gf180")


@dataclass(frozen=True)
class TXDomain:
    process: str
    topology: str
    model: Path
    coarse_latency_ui: float = 1.0

    def __post_init__(self):
        if self.process not in PROCESSES or self.topology not in TOPOLOGIES or not self.model.is_file():
            raise ValueError("Expected an installed TT model and known TX topology")

    @property
    def name(self):
        return f"{self.process}_{self.topology}"

    @property
    def nominal_vdd(self):
        return 1.8 if self.process == "sky130" else 3.3

    @property
    def length_um(self):
        return .15 if self.process == "sky130" else .28

    @property
    def names(self):
        extra = () if self.topology == "base" else (
            "pre3_n_um" if self.topology == "deeper" else "pre2_pullup_n_um",
        )
        return (*d.NAMES, *extra)

    @property
    def low(self):
        a = [.50, 1.5, .50, 1.4, 1., 1.]
        return np.array(a if self.topology == "base" else [*a, .75])

    @property
    def high(self):
        a = [3.0, 12., 4.5, 2.8, 3.5, 80.]
        return np.array(a if self.topology == "base" else [*a, 10.])

    def decode(self, point):
        point = np.asarray(point, dtype=float)
        if point.shape != self.low.shape or not np.isfinite(point).all() or not ((0 <= point) & (point <= 1)).all():
            raise ValueError("Invalid normalized sizing for the selected domain")
        return np.clip(self.low * (self.high / self.low) ** point, self.low, self.high)

    def encode(self, design):
        design = np.asarray(design, dtype=float)
        if design.shape != self.low.shape or not np.isfinite(design).all() or (
                (design < self.low) | (design > self.high)).any():
            raise ValueError("Invalid physical sizing for the selected domain")
        return (np.log(design / self.low) / np.log(self.high / self.low)).clip(0, 1)

    def reference(self, high_drive=False):
        a = [1.4, 6., 3., 2., 2., 3.] if high_drive else [1., 4., 2., 2., 2., 5.]
        return np.array(a if self.topology == "base" else [*a, a[1]])

    def model_token(self, polarity):
        return (f"sky130_fd_pr__{polarity}fet_01v8" if self.process == "sky130"
                else f"{polarity}mos_3p3")


@dataclass(frozen=True)
class MOS:
    name: str
    pins: tuple
    polarity: str
    controls: tuple

    def width(self, design):
        return float(np.prod(np.take(design, self.controls)))


def lane_mos(topology, lane):
    def inv(name, input_node, output_node, control):
        return [
            (name + "p", output_node, input_node, "vdd", "vdd", "p", (control, 3)),
            (name + "n", output_node, input_node, "0", "0", "n", (control,)),
        ]

    drive_p = "drive" if topology != "split" else "drive_p"
    rows = inv("pre1", "din", "pre", 0)
    if topology == "deeper":
        rows += inv("pre2", "pre", "pre_extra", 1) + inv("pre3", "pre_extra", "drive", 6)
    else:
        rows += inv("pre2", "pre", "drive", 1)
        if topology == "split":
            rows += inv("pre_pullup", "pre", drive_p, 6)
    for k in range(8):
        hp, fn, en, enb = (f"{name}{k}" for name in ("hp", "fn", "en", "enb"))
        rows.extend([
            (f"mh{k}", hp, enb, "vdd", "vdd", "p", (2, 3, 4)),
            (f"mp{k}", "tx", drive_p, hp, "vdd", "p", (2, 3)),
            (f"mn{k}", "tx", "drive", fn, "0", "n", (2,)),
            (f"mf{k}", fn, en, "0", "0", "n", (2, 4)),
        ])
    return [MOS(f"{n}_{lane}", tuple(f"{p}_{lane}" if p != "0" else p for p in (drain, gate, source, bulk)),
                pol, controls) for n, drain, gate, source, bulk, pol, controls in rows]


def channel_components(context, rs):
    """Yield the actual passive channel elements used in deck and graph."""
    components = []
    for i, lane in enumerate((context.lane0, context.lane1, context.lane1)):
        previous = f"pad_{i}"
        components.append(("R", f"term_{i}", f"tx_{i}", previous, rs, 5))
        for k, node in enumerate(("ch0", "ch1", "rx")):
            nxt = f"{node}_{i}"
            after_r = f"rl{k}_{i}" if lane.inductance_nh > 0 else nxt
            components.append(("R", f"ch{k}_{i}", previous, after_r, lane.resistance_ohm / 3, None))
            if lane.inductance_nh > 0:
                components.append(("L", f"ch{k}_{i}", after_r, nxt, lane.inductance_nh / 3, None))
            components.append(("C", f"ch{k}_{i}", nxt, "0", lane.capacitance_pf / 3, None))
            previous = nxt
        components.append(("C", f"rx_{i}", f"rx_{i}", "0", lane.rx_capacitance_pf, None))
    for i in (1, 2):
        for k, node in enumerate(("ch0", "ch1", "rx")):
            components.append(("C", f"coupled{k}_{i}", f"{node}_0", f"{node}_{i}", context.coupling_pf / 3, None))
    return components


def deck(domain, design, case):
    domain.encode(design)
    context = case.context
    c = context.lane0
    bits = np.vstack((case.payload(), replace(case, third=True).payload()[1]))
    if domain.topology == "deeper":
        bits = 1 - bits
    lines = [f"Three-lane SerDes {domain.name}", f'.include "{domain.model.resolve()}"',
             f".temp {c.temperature_c:.12g}", ".options reltol=1e-5 abstol=1e-12 vntol=1e-7"]
    prefix, unit = ("X", "") if domain.process == "sky130" else ("M", "u")
    for i, lane in enumerate((c, context.lane1, context.lane1)):
        body = lane_body(lane, 8, bits[i], case.points_per_ui, i)
        lines.extend(line for line in body if line.startswith(("V", "+")))
        for mos in lane_mos(domain.topology, i):
            lines.append(f"{prefix}{mos.name} {' '.join(mos.pins)} {domain.model_token(mos.polarity)} "
                         f"w={mos.width(design):.12g}{unit} l={domain.length_um:g}{unit}")
    units = {"R": "", "L": "n", "C": "p"}
    for kind, name, n1, n2, value, _ in channel_components(context, design[5]):
        lines.append(f"{kind}{name} {n1} {n2} {value:.12g}{units[kind]}")
    step = c.ui / case.points_per_ui
    stop = len(d.link.packet(bits[0])) * c.ui
    signals = " ".join(f"v(tx_{i}) v(rx_{i}) i(vdd_{i})" for i in range(LANES))
    lines += [".control", "set num_threads=1", "set noaskquit", "set wr_vecnames",
              "set wr_singlescale", "option numdgt=15", f"tran {step:.15g} {stop:.15g} 0 {step:.15g}",
              f"wrdata wave.txt {signals}", "quit", ".endc", ".end"]
    return "\n".join(lines) + "\n"


def cases_for(domain, root, index, bits, *, stress=False):
    def align(lane):
        return replace(lane, vdd=lane.vdd * domain.nominal_vdd, coarse_latency_ui=domain.coarse_latency_ui)

    return [replace(c, context=d.CoupledContext(align(c.context.lane0), align(c.context.lane1),
                                               c.context.coupling_pf)) for c in suite(root, index, bits, stress=stress)]


def simulate(domain, design, case, *, gear=False):
    binary, env = d.link.simulator()
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder)
        circuit = deck(domain, design, case)
        if gear:
            circuit = circuit.replace(".options ", ".options method=gear maxord=2 ", 1)
        (path / "link.cir").write_text(circuit)
        result = subprocess.run([binary, "-b", "link.cir"], cwd=path, env=env, capture_output=True,
                                text=True, timeout=360)
        if result.returncode or not (path / "wave.txt").is_file():
            raise RuntimeError((result.stdout + result.stderr)[-2000:])
        raw = np.loadtxt(path / "wave.txt", skiprows=1, ndmin=2)
    if raw.shape[1] != 10:
        raise ValueError("Unexpected 3-lane waveform columns")
    return raw[np.r_[np.diff(raw[:, 0]) > 0, True]]


def joined_frames(domain, design, cases):
    base = cases[0]
    guard = np.tile([0, 1], (LANES, GUARD_BITS // 2)).astype(np.uint8)
    lanes = [np.vstack((c.payload(), replace(c, third=True).payload()[1])) for c in cases]
    frames = [p for data in lanes for p in (data, guard)]
    packed = np.concatenate(frames[:-1], axis=1)
    stimulus = PacketStream(**dict(vars(base), bits=len(packed[0])), streams=tuple(x.tobytes() for x in packed))
    raw = simulate(domain, design, stimulus)
    outputs, offset = [], 0
    for case in cases:
        shifted = raw.copy()
        shifted[:, 0] -= offset * base.context.lane0.ui
        outputs.append(curve(shifted, case))
        offset += case.bits + GUARD_BITS
    return outputs


def packet(domain, design, cases, rx_policy=PRIMARY_RX, *, lane_margins=False):
    waves = joined_frames(domain, design, cases)
    score = assess(waves[:3], waves[3:], (rx_policy,))[rx_policy]
    if lane_margins:
        column = CODES.tolist().index(score["code"])
        score.update(lane_margins=[row[column] for row in waves[-1]["margin"]],
                     correlated=waves[-1]["correlated"])
    return dict(probe_seeds=[p["seed"] for p in waves[:3]], payload_seed=waves[-1]["seed"], **score)
