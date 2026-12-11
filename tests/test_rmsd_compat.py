"""CPU-only protection for scalar and singleton RMSD outputs."""

import ast
import copy
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import numpy as np
from superpose3d import Superpose3D

from cryo_module.rmsd_compat import rmsd_scalar


class RmsdCompatibilityTest(unittest.TestCase):
    def test_rmsd_return_types(self):
        for value in (0.25, np.float64(0.25), np.array(0.25),
                      np.array([0.25])):
            with self.subTest(value=value):
                self.assertEqual(rmsd_scalar(value), 0.25)

    def test_bad_rmsd_cardinality_does_not_hide_errors(self):
        for value in (np.array([]), np.array([0.25, 0.5])):
            with self.subTest(value=value), self.assertRaises(ValueError):
                rmsd_scalar(value)

    def test_real_superposition_scalar_can_populate_cost_matrix(self):
        fixed = np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0],
                          [0.0, 3.0, 0.0], [0.0, 0.0, 4.0]])
        mobile = fixed + np.array([5.0, -2.0, 3.0])
        rmsd, rotation, shift, _ = Superpose3D(fixed, mobile)
        costs = np.empty((1, 1))
        costs[0, 0] = rmsd_scalar(rmsd)
        self.assertAlmostEqual(costs[0, 0], 0.0, places=6)
        np.testing.assert_allclose(mobile @ rotation.T + shift, fixed,
                                   atol=1e-10)
        mobile[0, 0] += 0.5
        rmsd, rotation, shift, scale = Superpose3D(fixed, mobile)
        residual = fixed - (scale * (mobile @ rotation.T) + shift)
        expected = np.sqrt(np.mean(np.sum(residual ** 2, axis=1)))
        self.assertGreater(expected, 0.0)
        self.assertAlmostEqual(rmsd_scalar(rmsd), expected, places=10)

    def test_pre_align_assigns_fragment_to_unmatched_chain(self):
        # Load the actual method without importing the GPU/inference stack.
        path = Path(__file__).resolve().parents[1] / "cryo_module" / "AutoEM.py"
        tree = ast.parse(path.read_text())
        method, = [
            node for node in ast.walk(tree)
            if isinstance(node, ast.FunctionDef) and node.name == "initialModeling"
        ]
        api = Mock(side_effect=Superpose3D)
        ns = {"np": np, "copy": copy, "rmsd_scalar": rmsd_scalar,
              "superpose3d": SimpleNamespace(Superpose3D=api)}
        code = compile(ast.Module(body=[method], type_ignores=[]), str(path), "exec")
        exec(code, ns)

        # One extra trace overlaps more than seven positions with A, but
        # not with B; their shared positions are congruent after translation.
        a = np.arange(12)
        b = np.arange(12, 26)
        extra = np.arange(26, 39)
        pos = np.arange(20)
        cloud = np.c_[pos * 0.8, np.sin(pos), np.cos(pos * 0.6)]
        coords = np.vstack([cloud[:12], cloud[6:20] + [10.0, 0.0, 0.0],
                            cloud[:13] + [10.0, 0.0, 0.0]])
        scores = np.zeros((1, len(pos), len(coords)))
        for seq, trace, score in [(pos[:12], a, 3.0), (pos[6:20], b, 2.0),
                                  (pos[:13], extra, 1.0)]:
            scores[0, seq, trace] = score
        fasta = SimpleNamespace(
            sequence="A" * len(pos),
            chain_dict={key: SimpleNamespace(result=np.full(len(pos), -1))
                        for key in ("A", "B")},
        )
        state = SimpleNamespace(
            alignedFrags=[[(a, pos[:12]), (b, pos[6:20]), (extra, pos[:13])]],
            fasta_list=["model"], fastas={"model": fasta},
            seq_cand_AA_mat=scores, neigh_mat=np.ones((len(coords), len(coords))),
            dynamic_config=SimpleNamespace(protocol="pre_align"),
            CA_cands=coords,
            cand_self_dis=np.linalg.norm(coords[:, None] - coords[None, :], axis=-1),
        )
        ns["initialModeling"](state)
        api.assert_called_once()
        # B gained the low-score fragment before B's own trace starts, and
        # the overlapping positions keep the higher-score B assignments.
        self.assertEqual(fasta.chain_dict["B"].result[3], extra[3])
        self.assertEqual(fasta.chain_dict["B"].result[9], b[3])
