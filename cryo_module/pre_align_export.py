"""Restore retained FASTA positions in pre_align PDBs without changing atoms."""
from pathlib import Path
from string import digits
from tempfile import TemporaryDirectory

_CHAIN_IDS = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz" + digits
_ONE_LETTER = "ACDEFGHIKLMNPQRSTVWY"
_THREE_LETTER = (
    "ALA CYS ASP GLU PHE GLY HIS ILE LYS LEU MET ASN PRO GLN ARG SER THR VAL TRP TYR"
).split()
_RESIDUES = dict(zip(_ONE_LETTER, _THREE_LETTER))


def _residue_records(pdb):
    for line in pdb.splitlines(keepends=True):
        if line.startswith(("ATOM  ", "HETATM")):
            if len(line.rstrip("\r\n")) < 54 or line[26] != " ":
                raise ValueError("Unexpected atom record in pre_align PDB export")
            yield line, (line[21], int(line[22:26])), line[17:20].strip()
        else:
            yield line, None, None


def _make_mapping(pdb, retained):
    """Bind sampled compact keys to exact positions produced by gapThreading."""
    if not retained or len(retained) > len(_CHAIN_IDS):
        raise ValueError("pre_align export requires 1 to 62 represented PDB chains")
    # Separate FASTA records can share a parsed ID. Retain the emitted unique
    # chain IDs for the whole file when parsed input IDs are ambiguous.
    requested = {chain for chain, _ in retained}
    if not requested <= set(_CHAIN_IDS):
        raise ValueError("Expected one alphanumeric character per parsed chain ID")
    unique = len(requested) == len(retained)
    mapping = {}
    remarks = []
    for number, (requested_id, positions) in enumerate(retained, 1):
        if not positions:
            raise ValueError("Unexpected empty chain in pre_align export metadata")
        compact_chain = _CHAIN_IDS[number - 1]
        out_chain = requested_id if unique else compact_chain
        if not unique:
            remarks.append(
                f"REMARK 950 RETAINED MODEL CHAIN {number}: "
                f"PARSED FASTA ID {requested_id}, EXPORTED AS {out_chain}\n"
            )
        last = 0
        for compact_pos, (fasta_pos, residue) in enumerate(positions, 1):
            if not last < fasta_pos <= 9999:
                raise ValueError("FASTA positions must increase and fit the PDB residue field")
            last = fasta_pos
            mapping[compact_chain, compact_pos] = (out_chain, fasta_pos, _RESIDUES[residue])

    observed = {}
    for _, key, residue in _residue_records(pdb):
        if key is not None:
            if key in observed and observed[key] != residue:
                raise ValueError("Conflicting residues at one sampled PDB identifier")
            observed[key] = residue
    if list(observed) != list(mapping) or any(observed[k] != v[2] for k, v in mapping.items()):
        raise ValueError("Sampled PDB does not match ordered pre_align residue metadata")
    return mapping, "".join(remarks)


def _relabel(pdb, mapping):
    """Rewrite only atom identifiers; leave the coordinate columns unchanged."""
    lines = []
    for line, key, residue in _residue_records(pdb):
        if key is not None:
            if key not in mapping or mapping[key][2] != residue:
                raise ValueError("Cannot validate residue IDs in exported pre_align PDB")
            chain, fasta_pos, _ = mapping[key]
            # Keep Chroma's redundant segment-ID column consistent as needed.
            seg = line[72:76]
            if len(seg) == 4 and seg.strip() == key[0]:
                line = line[:72] + f"{chain:<4}" + line[76:]
            line = line[:21] + chain + f"{fasta_pos:4d}" + line[26:]
        lines.append(line)
    return "".join(lines)


def _terminate_segments(pdb, expected, require_complete):
    """Verify known residue keys and write TER at chain ends and sequence gaps."""
    seen = set()
    previous = None
    previous_name = None
    serial = 0
    lines = []

    def next_serial():
        nonlocal serial
        serial += 1
        if serial > 99999:
            raise ValueError("pre_align PDB atom/TER serials exceed the PDB field width")
        return serial

    def terminate():
        if previous is not None:
            chain, pos = previous
            lines.append(f"TER   {next_serial():5d}      {previous_name:3s} {chain}{pos:4d}\n")

    for line, key, name in _residue_records(pdb):
        if key is None:
            if line.startswith(("ANISOU", "CONECT", "MODEL ", "ENDMDL")):
                raise ValueError("Unexpected indexed record in pre_align PDB")
            if not line.startswith(("TER", "END")):
                lines.append(line)
            continue
        if key not in expected or expected[key] != name:
            raise ValueError("Residue identity not present in retained pre_align metadata")
        if key != previous:
            if key in seen:
                raise ValueError("One residue appeared in multiple PDB blocks")
            if previous is not None and (key[0] != previous[0] or key[1] != previous[1] + 1):
                terminate()
            previous, previous_name = key, name
            seen.add(key)
        lines.append(line[:6] + f"{next_serial():5d}" + line[11:])
    if not seen or (require_complete and seen != set(expected)):
        raise ValueError("Incomplete residue mapping in exported pre_align PDB")
    terminate()
    lines.append("END\n")
    return "".join(lines)


def write_pre_align_pdb(protein, path, retained, rebuild=None):
    """Restore true FASTA positions and make PULCHRA respect missing residues."""
    path = Path(path)
    legacy = protein.sys.to_PDB_string()
    mapping, remarks = _make_mapping(legacy, retained)
    expected = {(chain, pos): name for chain, pos, name in mapping.values()}
    numbered = _terminate_segments(_relabel(legacy, mapping), expected, require_complete=True)
    path.write_text(remarks + numbered, encoding="ascii")
    if rebuild is not None:
        with TemporaryDirectory(dir=path.parent, prefix=".e3-rebuild-") as tmp:
            # Stable basename: run_pulchra uses underscores as fragment field separators.
            source = Path(tmp) / "numbered.pdb"
            source.write_text(numbered, encoding="ascii")
            rebuilt = rebuild(dir=tmp, pdbfile=str(source), name="numbered")
            if rebuilt is None:
                raise ValueError("PULCHRA produced no pre_align PDB")
            result = _terminate_segments(
                Path(rebuilt).read_text(encoding="ascii"), expected, require_complete=False
            )
        path.with_name(path.stem + "_all_atom_model.pdb").write_text(remarks + result, encoding="ascii")
