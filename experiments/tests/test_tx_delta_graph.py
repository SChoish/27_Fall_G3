from unittest import TestCase

import numpy as np
import torch

from experiments.collect_tx_deltas import collection_plan, design_id
from experiments.train_tx_deltas import eligible_neighbors, orient
from experiments.tx_delta_graph import SharedDelta, batch_graphs, circuit_graph
from experiments.tx_pdk_three_lane import SKY_MODEL, TXDomain, cases_for, deck


class DeltaGraphsTests(TestCase):
    def test_ports_and_controls_match_the_emitted_deck(self):
        for topology, count in (("base", 108), ("deeper", 114), ("split", 114)):
            domain = TXDomain("sky130", topology, SKY_MODEL)
            x = domain.reference().tolist()
            case = cases_for(domain, 49101, 12, 64)[3]
            text = deck(domain, x, case)
            graph = circuit_graph(domain, x, case)
            self.assertEqual(sum(r.startswith("X") for r in text.splitlines()), count)
            self.assertEqual(int(graph.nodes[:, 0].sum()), count)
            self.assertEqual(int(graph.nodes[:, 2].sum()), len(domain.names))
            self.assertEqual(int(graph.nodes[:, 3].sum()), 3)
            self.assertEqual([len(graph.edges[i]) for i in (0, 2, 4, 6)], [count] * 4)
            self.assertEqual(sum(line.startswith("Ccoupled") for line in text.splitlines()), 6)

    def test_pair_difference_is_antisymmetric_and_zero_on_identical_designs(self):
        domain = TXDomain("sky130", "split", SKY_MODEL)
        case = cases_for(domain, 49101, 12, 64)[3]
        a, b = [batch_graphs([circuit_graph(domain, domain.reference(high), case)], "cpu") for high in (False, True)]
        model = SharedDelta()
        with torch.no_grad():
            ab, z = model.difference(a, b)
            ba, reverse = model.difference(b, a)
            same, _ = model.difference(a, a)
        torch.testing.assert_close(ab, -ba, rtol=0., atol=0.)
        torch.testing.assert_close(z, -reverse, rtol=0., atol=0.)
        self.assertEqual(torch.count_nonzero(same).item(), 0)

    def test_source_points_are_disjoint_symmetric_local_moves(self):
        domain = TXDomain("sky130", "split", SKY_MODEL)
        plan = collection_plan(domain, 46110)
        points = []
        for entry in plan:
            center = np.log(entry["center"])
            points.append(entry["center"])
            self.assertEqual([sum(abs(v) > 0 for v in row["direction"]) for row in entry["directions"]], [1, 1, 2, 2])
            for row in entry["directions"]:
                a, b = [np.log(row[k]) for k in ("negative", "positive")]
                np.testing.assert_allclose(a+b, 2*center, atol=1e-12)
                self.assertLessEqual(max(abs(b-center)), .06 + 1e-12)
                points.extend(row[k] for k in ("negative", "positive"))
        self.assertEqual(len(points), 72)
        self.assertEqual(len(set(map(design_id, points))), 72)

    def test_neutral_or_shared_endpoints_cannot_be_contrast_matches(self):
        def row(domain, a, b, delta):
            return dict(domain=domain, condition=0, anchor=0, a=[a], b=[b],
                        base=[1., .1, .2], end=[1., .1, .2], delta=delta, a_pass=True, b_pass=True)
        rows = [
            row("one", 0, 1, [-.05, .10, .0]),
            row("two", 0, 2, [-.05, .10, .0]),
            row("two", 3, 4, [-.06, .11, .0]),
            row("two", 5, 6, [-.04, -.1, .0]),
            row("two", 7, 8, [-.05, .001, .0]),
        ]
        matches = eligible_neighbors(rows, np.ones(3), False, np.random.default_rng(7))
        self.assertEqual(matches[0], (2, 3))
        self.assertEqual(matches[4], ())
        directed = orient(rows)
        self.assertEqual(directed[5]["anchor"], rows[0]["anchor"])
        self.assertEqual(directed[5]["a"], rows[0]["b"])
        self.assertEqual(directed[5]["delta"], [.05, -.10, -.0])
