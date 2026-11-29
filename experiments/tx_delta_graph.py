"""Typed circuit graphs and shared encoders for measured sizing deltas."""
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.nn.functional import normalize

from experiments.tx_pdk_three_lane import channel_components, lane_mos


FEATURES = 20
RELATIONS = 14
CONTEXT = 15


@dataclass
class CircuitGraph:
    nodes: np.ndarray
    edges: tuple
    context: np.ndarray


def condition_vector(case):
    a, b = case.context.lane0, case.context.lane1
    return np.array([
        a.vdd / 3.3, a.temperature_c / 100., np.log(a.ui * 1e9),
        a.resistance_ohm / 50., b.resistance_ohm / 50.,
        a.inductance_nh, b.inductance_nh,
        a.capacitance_pf, b.capacitance_pf, a.rx_capacitance_pf,
        case.context.coupling_pf, a.clock_offset_ui, b.clock_offset_ui,
        a.coarse_latency_ui, float(case.correlated),
    ], dtype=np.float32)


def circuit_graph(domain, design, case):
    """Build typed edges from the devices and passives emitted into the SPICE deck."""
    u = domain.encode(design)
    nodes, nets = [], {}
    pins = [[] for _ in range(RELATIONS)]

    def node(kind, values):
        x = np.zeros(FEATURES, dtype=np.float32)
        x[kind] = 1.
        for i, value in values.items():
            x[i] = value
        nodes.append(x)
        return len(nodes) - 1

    def net(name):
        if name not in nets:
            nets[name] = node(1, {6: name == "0", 7: name.startswith("vdd_"), 8: name.startswith("din_")})
        return nets[name]

    def connect(a, b, kind):
        pins[2 * kind].append((a, b))
        pins[2 * kind + 1].append((b, a))

    controls = [
        node(2, {9: u[i], 10: np.log(domain.low[i]), 11: np.log(domain.high[i]), 12: np.log(value),
                 13: domain.names[i].endswith("_ohm")})
        for i, value in enumerate(design)
    ]
    for lane in range(3):
        for transistor in lane_mos(domain.topology, lane):
            i = node(0, {6: transistor.polarity == "p", 7: np.log(transistor.width(design)),
                         8: np.log(domain.length_um), 13: lane == 0})
            for pin_type, pin in enumerate(transistor.pins):
                connect(i, net(pin), pin_type)
            for control in transistor.controls:
                connect(controls[control], i, 4)
        rx = node(3, {13: lane == 0})
        connect(net(f"rx_{lane}"), rx, 5)
    for kind, _, a, b, value, control in channel_components(case.context, design[5]):
        if not value:
            continue
        i = node(4, {15 + "RLC".index(kind): 1., 18: np.log(value)})
        for pin in (a, b):
            connect(i, net(pin), 6)
        if control is not None:
            connect(controls[control], i, 4)
    return CircuitGraph(np.stack(nodes), tuple(np.array(e, dtype=np.int64).reshape(-1, 2) for e in pins),
                        condition_vector(case))


@dataclass
class GraphBatch:
    nodes: torch.Tensor
    edges: tuple
    graph_ids: torch.Tensor
    context: torch.Tensor


def batch_graphs(graphs, device):
    features = torch.from_numpy(np.concatenate([g.nodes for g in graphs])).to(device)
    sizes = [len(g.nodes) for g in graphs]
    offsets = np.cumsum(np.asarray([0, *sizes[:-1]], dtype=np.int64))
    all_edges = []
    for edge_type in range(RELATIONS):
        edge = np.vstack([g.edges[edge_type] + k for g, k in zip(graphs, offsets)])
        src, dst = torch.from_numpy(edge.T.copy()).to(device)
        degree = np.bincount(edge[:, 1], minlength=len(features)).clip(1)
        all_edges.append((src, dst, torch.from_numpy((1. / degree).astype(np.float32)).to(device)))
    contexts = torch.from_numpy(np.stack([g.context for g in graphs])).to(device)
    graph_ids = torch.from_numpy(np.repeat(np.arange(len(sizes)), sizes)).to(device)
    return GraphBatch(features, tuple(all_edges), graph_ids, contexts)


def mean_by_graph(x, graph_ids, mask, count):
    ids = graph_ids[mask]
    total = x.new_zeros((count, x.shape[1])).index_add_(0, ids, x[mask])
    denominator = torch.bincount(ids, minlength=count).clamp_min(1).to(x.dtype)
    return total / denominator[:, None]


class TypedMean(nn.Module):
    def __init__(self, hidden, use_edges=True):
        super().__init__()
        self.self_linear = nn.Linear(hidden, hidden)
        self.messages = nn.ModuleList([nn.Linear(hidden, hidden, bias=False) for _ in range(RELATIONS)]
                                      if use_edges else [])
        self.norm = nn.LayerNorm(hidden)

    def forward(self, values, edges):
        update = self.self_linear(values)
        for layer, (source, target, reciprocal) in zip(self.messages, edges):
            if len(source):
                mean = torch.zeros_like(values).index_add_(0, target, values[source])
                update = update + layer(mean * reciprocal[:, None])
        return torch.nn.functional.silu(self.norm(update))


class SharedDelta(nn.Module):
    def __init__(self, hidden=64, use_edges=True):
        super().__init__()
        self.stem = nn.Linear(FEATURES, hidden)
        self.message_layers = nn.ModuleList(TypedMean(hidden, use_edges) for _ in range(3))
        self.head = nn.Sequential(nn.Linear(2 * hidden + CONTEXT, hidden), nn.SiLU(), nn.Linear(hidden, 3))
        self.projection = nn.Linear(2 * hidden, 32, bias=False)

    def encode(self, batch):
        x = torch.nn.functional.silu(self.stem(batch.nodes))
        for layer in self.message_layers:
            x = layer(x, batch.edges)
        count = len(batch.context)
        tx = mean_by_graph(x, batch.graph_ids, batch.nodes[:, 0] != 0, count)
        rx = mean_by_graph(x, batch.graph_ids, batch.nodes[:, 3] != 0, count)
        return torch.cat((tx, rx), dim=1)

    def response(self, batch, encoded=None):
        if encoded is None:
            encoded = self.encode(batch)
        return self.head(torch.cat((encoded, batch.context), dim=1))

    def difference(self, a, b):
        ha, hb = self.encode(a), self.encode(b)
        delta = self.response(b, hb) - self.response(a, ha)
        representation = normalize(self.projection(hb - ha), dim=-1)
        return delta, representation


class PacketDeltaPredictor:
    """Bind a frozen delta regressor to the target's four development packet conditions."""
    def __init__(self, model, domain, cases, device="cpu", batch_size=32):
        self.model, self.domain, self.cases = model.eval().to(device), domain, tuple(cases)
        self.device, self.batch_size = device, batch_size
        if len(self.cases) != 4:
            raise ValueError("Expected one short packet from each of four development channels")

    @torch.no_grad()
    def __call__(self, anchor, candidates):
        all_points = np.vstack((anchor, candidates))
        graphs = [circuit_graph(self.domain, self.domain.decode(point), case)
                  for point in all_points for case in self.cases]
        predictions = []
        for i in range(0, len(graphs), self.batch_size):
            batch = batch_graphs(graphs[i:i + self.batch_size], self.device)
            predictions.append(self.model.response(batch).cpu().numpy())
        outputs = np.concatenate(predictions).reshape(len(all_points), 4, 3)
        delta = outputs[1:] - outputs[:1]
        return np.c_[delta[:, :, 0].mean(axis=1), delta[:, :, 1:].reshape(-1, 8)]
