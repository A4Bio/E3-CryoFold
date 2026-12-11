import ast
import os
import platform
import sys
import shlex
import shutil
import subprocess
import tempfile
import time
import unittest
from argparse import ArgumentParser
from functools import partial
from unittest.mock import Mock, patch
from pathlib import Path
from types import SimpleNamespace

from cryo_module.pre_align_export import _make_mapping, _relabel, _terminate_segments, write_pre_align_pdb


def make_atom(serial, chain, pos, name="CA", residue="ALA"):
    return (
        f"ATOM  {serial:5d} {name:^4s} {residue:3s} {chain}{pos:4d}    "
        f"{serial:8.3f}{2:8.3f}{3:8.3f}{1:6.2f}{0:6.2f}      {chain:<4s}\n"
    )


def make_structure(pdb):
    return SimpleNamespace(sys=SimpleNamespace(to_PDB_string=lambda: pdb))


class PreAlignExportTest(unittest.TestCase):
    def test_relabel_preserves_atoms_and_marks_gap(self):
        pdb = make_atom(1, "A", 1) + make_atom(2, "A", 2) + "TER\nEND\n"
        retained = [("Q", ((302, "A"), (390, "A")))]
        mapping, remarks = _make_mapping(pdb, retained)
        result = _relabel(pdb, mapping)
        self.assertEqual(result, make_atom(1, "Q", 302) + make_atom(2, "Q", 390) + "TER\nEND\n")
        numbered = _terminate_segments(result, {("Q", 302): "ALA", ("Q", 390): "ALA"}, True)
        self.assertEqual([line[:6].strip() for line in numbered.splitlines()],
                         ["ATOM", "TER", "ATOM", "TER", "END"])
        self.assertEqual([int(line[6:11]) for line in numbered.splitlines()[:4]], [1, 2, 3, 4])
        self.assertEqual([line[30:54] for line in numbered.splitlines() if line.startswith("ATOM")],
                         [line[30:54] for line in pdb.splitlines()[:2]])
        self.assertEqual([line[30:54] for line in result.splitlines()[:2]],
                         [line[30:54] for line in pdb.splitlines()[:2]])

    def test_alias_collision_does_not_capture_later_explicit_chain(self):
        pdb = make_atom(1, "A", 1) + make_atom(2, "B", 1) + make_atom(3, "C", 1)
        retained = [("A", [(5, "A")]), ("A", [(23, "A")]), ("B", [(8, "A")])]
        mapping, remarks = _make_mapping(pdb, retained)
        self.assertIn("PARSED FASTA ID A, EXPORTED AS B", remarks)
        self.assertEqual([target[:2] for target in mapping.values()], [("A", 5), ("B", 23), ("C", 8)])

    def test_invalid_fields_and_mismatches_fail_closed(self):
        pdb = make_atom(1, "A", 1)
        for invalid in (
            [],
            [("XX", [(1, "A")])],
            [("A", [(10000, "A")])],
            [("A", [(1, "A")])] * 63,
            [("A", [(2, "A"), (1, "A")])],
            [("A", [(1, "A"), (2, "A")])],
            [("A", [(1, "T")])],
        ):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                _make_mapping(pdb, invalid)
        mapping, _ = _make_mapping(pdb, [("A", [(1, "A")])])
        expected = {(chain, pos): residue for chain, pos, residue in mapping.values()}
        for invalid in ("", make_atom(2, "A", 2), make_atom(1, "A", 1, residue="THR")):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                _terminate_segments(invalid, expected, require_complete=False)

    def test_rebuild_sees_numbered_gaps_and_validates_subset(self):
        pdb = make_atom(1, "A", 1) + make_atom(2, "A", 2)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "output_with_underscores.pdb"
            def rebuild(dir, pdbfile, name):
                text = Path(pdbfile).read_text()
                self.assertEqual([int(line[22:26]) for line in text.splitlines()
                                  if line.startswith("ATOM")], [11, 19])
                self.assertEqual(text.count("\nTER"), 2)
                self.assertEqual(name, "numbered")
                output = Path(dir) / "fragment-rebuild.pdb"
                output.write_text(make_atom(2, "G", 19, name="CB"))
                return output
            write_pre_align_pdb(make_structure(pdb), path, [("G", [(11, "A"), (19, "A")])], rebuild)
            self.assertEqual(path.read_text().count("\nTER"), 2)
            result = path.with_name("output_with_underscores_all_atom_model.pdb").read_text()
            self.assertEqual([line[21:26] for line in result.splitlines() if line.startswith("ATOM")], ["G  19"])
            self.assertEqual(len(list(Path(d).iterdir())), 2)

    def test_actual_bundled_pulchra_preserves_numbering(self):
        # Load only the real entry function, not the unrelated GPU dependencies.
        repo = Path(__file__).resolve().parents[1]
        source = repo / "cryo_module/AutoEM.py"
        runner = repo / "cryo_module/pulchra304/src/pulchra"
        if not (runner.is_file() and os.access(runner, os.X_OK) and
                sys.platform.startswith("linux") and platform.machine() in {"x86_64", "AMD64"}):
            self.skipTest("executable bundled PULCHRA unavailable")
        tree = ast.parse(source.read_text())
        func = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "run_pulchra")
        env = {"os": os, "time": time, "shlex": shlex, "shutil": shutil, "subprocess": subprocess}
        exec(compile(ast.Module(body=[func], type_ignores=[]), str(source), "exec"), env)
        # Straight synthetic C-alpha positions; no particular protein or dataset.
        pdb = "".join(make_atom(i, "A", i) for i in range(1, 10))
        positions = [(i, "A") for i in range(1, 5)] + [(i, "A") for i in range(10, 15)]
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "test_export.pdb"
            def rebuild(dir, pdbfile, name):
                return env["run_pulchra"](dir, str(runner), pdbfile, name)
            write_pre_align_pdb(make_structure(pdb), path, [("Z", positions)], rebuild)
            rebuilt = path.with_name("test_export_all_atom_model.pdb").read_text().splitlines()
            residue_ids = {(line[21], int(line[22:26])) for line in rebuilt if line.startswith("ATOM")}
            self.assertEqual(residue_ids, {("Z", pos) for pos, _ in positions})
            self.assertEqual(sum(line.startswith("TER") for line in rebuilt), 2)


    def test_cli_uses_new_writer_only_for_pre_align(self):
        source = Path(__file__).resolve().parents[1] / "inference.py"
        tree = ast.parse(source.read_text())
        main = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "main")
        for protocol in ("pre_align", "denovo", "seq_free", "seq_free_denovo"):
            with self.subTest(protocol=protocol):
                protein = SimpleNamespace(to_PDB=Mock())
                processor = SimpleNamespace(pre_align_export=[("Z", [(3, "A")])])
                model = Mock()
                model.to.return_value = model
                model.infer.return_value = protein
                model.cryo_processer = processor
                cls = Mock(return_value=model)
                def add_model_args(parser):
                    parser.set_defaults(pulchra=True, pulchra_path="bundled")
                    return parser
                cls.add_model_specific_args.side_effect = add_model_args
                original = Mock()
                new = Mock()
                env = {
                    "pl": Mock(), "ArgumentParser": ArgumentParser, "E3CryoFold2": cls,
                    "run_pulchra": original, "write_pre_align_pdb": new, "partial": partial,
                }
                exec(compile(ast.Module(body=[main], type_ignores=[]), str(source), "exec"), env)
                with patch.object(sys, "argv", [str(source), "--protocol", protocol]):
                    env["main"]()
                if protocol == "pre_align":
                    new.assert_called_once()
                    self.assertIs(new.call_args.args[0], protein)
                    self.assertIs(new.call_args.args[2], processor.pre_align_export)
                    rebuild = new.call_args.args[3]
                    rebuild(dir="scratch", pdbfile="numbered.pdb", name="numbered")
                    original.assert_called_once_with(dir="scratch", pdbfile="numbered.pdb",
                                                     name="numbered", pulchar_path="bundled")
                    protein.to_PDB.assert_not_called()
                else:
                    new.assert_not_called()
                    original.assert_called_once()
                    protein.to_PDB.assert_called_once()
