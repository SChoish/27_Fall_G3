"""Common three-probe RX calibration and packet scoring for the 3-lane TX study."""
from dataclasses import asdict, dataclass, replace

import numpy as np

from experiments.analyze_phase_feedback import choose, score
from experiments.d2d_three_lane import Pair
from experiments.run_phase_feedback import CODES, curve, d, suite, transient


RX_POLICIES = ("fixed32", "grid", "quadratic")
PRIMARY_RX = "quadratic"
BOUNDED_RX = "quadratic_bounded"
QUADRATIC_RX_POLICIES = (PRIMARY_RX, BOUNDED_RX)
PROBE_BITS = 64
LANES = 3
MARGIN_MIN = .08
OVERSHOOT_MAX = .2
GUARD_BITS = 8


@dataclass(frozen=True)
class PacketStream(Pair):
    streams: tuple[bytes, ...] = ()

    def payload(self):
        return np.stack([np.frombuffer(self.streams[i], dtype=np.uint8)
                         for i in (0, 2 if self.third else 1)])


def joined_packet(design, cases):
    """Read three probe frames and one validation frame from one transient."""
    base = cases[0]
    if len(cases) != 4 or any(c.context != base.context for c in cases):
        raise ValueError("A joined measurement needs four frames in one channel")
    if any(c.bits != PROBE_BITS for c in cases[:3]):
        raise ValueError("Unexpected calibration frame length")
    guard = np.tile([0, 1], (LANES, GUARD_BITS // 2)).astype(np.uint8)
    segments = [np.vstack([c.payload(), replace(c, third=True).payload()[1]]) for c in cases]
    pieces = [part for bits in segments for part in (bits, guard)]
    payload = np.concatenate(pieces[:-1], axis=1)
    packed = PacketStream(**asdict_shallow(base, len(payload[0])),
                          streams=tuple(bits.tobytes() for bits in payload))
    raw = transient(design, packed)
    measured = []
    offset = 0
    for case in cases:
        shifted = raw.copy()
        shifted[:, 0] -= offset * base.context.lane0.ui
        measured.append(curve(shifted, case))
        offset += case.bits + GUARD_BITS
    return measured


def asdict_shallow(case, bits):
    fields = vars(case).copy()
    return dict(fields, bits=bits)


def assess(probes, validation, policies=RX_POLICIES):
    table = np.asarray([p["margin"] for p in probes])
    episode = dict(validation=validation)
    result = {}
    for name in policies:
        bounded = name == BOUNDED_RX
        code, observed = choose(PRIMARY_RX if bounded else name, [], lambda step, phase: table[step, :, phase],
                                bound_quadratic=bounded)
        packets = [p for p in probes[:len(observed)]]
        result[name] = dict(
            code=int(CODES[code]), probes=observed,
            training_bits_per_lane=sum(p["bits"] for p in packets),
            training_tx_pj_link=sum(LANES * p["bits"] * p["energy"] for p in packets),
            **score(episode, code),
        )
    return result


def development_cases(root, index, stage):
    bits = 64 if stage == "search" else 128
    frames = suite(root, index, bits)
    indices = (3,) if stage == "search" else (4, 5)
    return [(*frames[:3], frames[i]) for i in indices]


def development_packet(design, cases):
    waves = joined_packet(design, cases)
    result = assess(waves[:3], waves[3:], (PRIMARY_RX,))[PRIMARY_RX]
    return dict(probe_seeds=[p["seed"] for p in waves[:3]], payload_seed=waves[3]["seed"],
                **result)


def holdout_episode(design, root, index):
    cases = suite(root, index, 512)
    waves = [curve(transient(design, c), c) for c in cases]
    return dict(channel=index, context=asdict(cases[0].context),
                probe=waves[:3], validation=waves[3:], methods=assess(waves[:3], waves[3:]))
