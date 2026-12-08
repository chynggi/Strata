"""The Qwen4 control vector this repo pins: the file's shape against the engine's loader, and the flags.

The engine takes llama.cpp-format control vectors (engine/src/program/generate.cpp load_control_vectors): a GGUF whose
general.architecture is "controlvector", with one f32 `direction.<layer>` tensor of n_embd per layer, applied on the
residual stream of a layer range at a scale and in a mode.  Those rules are restated here so a pinned row cannot drift
from a loader the tests cannot run (the vector needs a loaded model, which this machine cannot hold).

The published file is alesha-pro's Qwen4 vector.  Its effect numbers are the publisher's (one RTX 3090 24 GB); nothing
here re-measures them.
"""
from __future__ import annotations

import math
import struct
import tempfile
import unittest
from pathlib import Path

from strata_control import qwen4_family


def write_control_vector(path: Path, *, layers: int, n_embd: int, arch: str = "controlvector",
                         hint: str = "qwen4exp", dtype: int = 0) -> Path:
    """A minimal control-vector GGUF v3: `direction.1` .. `direction.<layers>`, f32 by default."""
    names = [f"direction.{layer}" for layer in range(1, layers + 1)]
    meta = [("general.architecture", arch), ("controlvector.model_hint", hint),
            ("controlvector.layers", layers)]
    buf = bytearray(b"GGUF")
    buf += struct.pack("<IQQ", 3, len(names), len(meta))

    def put_str(text: str) -> None:
        raw = text.encode("utf-8")
        buf.extend(struct.pack("<Q", len(raw)))
        buf.extend(raw)

    for key, value in meta:
        put_str(key)
        if isinstance(value, str):
            buf += struct.pack("<I", 8)
            put_str(value)
        else:
            buf += struct.pack("<I", 4) + struct.pack("<I", int(value))
    nbytes = n_embd * 4
    for i, name in enumerate(names):                      # layouts: the loader reads offsets into the payload
        put_str(name)
        buf += struct.pack("<I", 1) + struct.pack("<Q", n_embd) + struct.pack("<I", dtype)
        buf += struct.pack("<Q", i * nbytes)
    buf += bytes(nbytes * len(names))
    path.write_bytes(bytes(buf))
    return path


def loader_accepts(path: Path, *, n_layers: int = 40, n_embd: int = 2048) -> list[str]:
    """The refusal reasons load_control_vectors would give, in its own order (empty = it loads)."""
    raw = path.read_bytes()
    handle = path.open("rb")
    handle.read(4)
    _version, n_tensors, n_kv = struct.unpack("<IQQ", handle.read(20))

    def read_str() -> str:
        (length,) = struct.unpack("<Q", handle.read(8))
        return handle.read(length).decode("utf-8", "replace")

    meta: dict = {}
    for _ in range(n_kv):
        key = read_str()
        (kind,) = struct.unpack("<I", handle.read(4))
        if kind == 8:
            meta[key] = read_str()
        elif kind == 4:
            (meta[key],) = struct.unpack("<I", handle.read(4))
        else:
            raise AssertionError(f"test helper: unexpected metadata type {kind}")
    tensors = []
    for _ in range(n_tensors):
        name = read_str()
        (ndims,) = struct.unpack("<I", handle.read(4))
        shape = struct.unpack("<" + "Q" * ndims, handle.read(8 * ndims))
        (dtype,) = struct.unpack("<I", handle.read(4))
        (offset,) = struct.unpack("<Q", handle.read(8))
        tensors.append((name, shape, dtype, offset))
    data_start = handle.tell()
    handle.close()

    problems: list[str] = []
    if meta.get("general.architecture") != "controlvector":
        problems.append("not a control vector GGUF (general.architecture is not 'controlvector')")
    hint = meta.get("controlvector.model_hint")
    if hint is not None and hint != "qwen4exp":
        problems.append(f"made for '{hint}', not qwen4exp")
    found = 0
    payload = len(raw) - data_start
    for name, shape, dtype, offset in tensors:
        if not name.startswith("direction."):
            continue
        try:
            layer = int(name[10:])
        except ValueError:
            continue
        if layer < 1 or layer >= n_layers:                # layer 0 has no vector; past the model is ignored
            continue
        if dtype != 0 or math.prod(shape) != n_embd:
            problems.append(f"{name} must be {n_embd} f32")
            continue
        need = n_embd * 4
        if offset > payload or need > payload - offset:
            problems.append(f"{name} is truncated")
            continue
        found += 1
    if found == 0:
        problems.append("no direction.<layer> tensors")
    return problems


class ThePinnedVectorRow(unittest.TestCase):
    def test_the_row_names_a_published_file_and_its_flags(self):
        row = qwen4_family.GGUF_CONTROL_VECTORS["alesha-nht"]
        self.assertTrue(row["name"].endswith(".gguf"))
        self.assertEqual(row["layers"], (1, 39), "the file carries direction.1 .. direction.39")
        self.assertIn(row["mode"], ("add", "project"))
        self.assertIn(row["dir"], ("per-layer", "single"))
        self.assertGreater(row["bytes"], 0)
        self.assertIn("not re-measured", row["about"], "the effect numbers are the publisher's")

    def test_a_vector_for_every_trunk_layer_loads(self):
        with tempfile.TemporaryDirectory() as d:
            path = write_control_vector(Path(d) / "cvec.gguf", layers=39, n_embd=2048)
            self.assertEqual(loader_accepts(path), [])

    def test_the_loader_refuses_what_it_should(self):
        with tempfile.TemporaryDirectory() as d:
            wrong_arch = write_control_vector(Path(d) / "a.gguf", layers=39, n_embd=2048, arch="qwen4exp")
            self.assertTrue(any("not a control vector" in p for p in loader_accepts(wrong_arch)))
            wrong_type = write_control_vector(Path(d) / "b.gguf", layers=39, n_embd=2048, dtype=1)
            self.assertTrue(any("must be 2048 f32" in p for p in loader_accepts(wrong_type)))
            wrong_width = write_control_vector(Path(d) / "c.gguf", layers=39, n_embd=1024)
            self.assertTrue(any("must be 2048 f32" in p for p in loader_accepts(wrong_width)))

    def test_layer_range_stops_at_the_model(self):
        # A vector past the trunk is ignored, not refused (llama.cpp's rule); all-blank means no direction at all.
        with tempfile.TemporaryDirectory() as d:
            past = write_control_vector(Path(d) / "d.gguf", layers=1, n_embd=2048)
            path = Path(d) / "e.gguf"
            path.write_bytes(past.read_bytes().replace(b"direction.1", b"direction.99"))
            self.assertTrue(any("no direction" in p for p in loader_accepts(path)))


class TheFlags(unittest.TestCase):
    def test_the_pinned_flags_match_the_published_recipe(self):
        args = qwen4_family.control_vector_args()
        self.assertEqual(args, ["--control-vector-scaled", "qwen4-35b-a3b-cvec-nht.gguf:1",
                                "--control-vector-layer-range", "1", "39",
                                "--cvec-mode", "project", "--cvec-dir", "per-layer"])

    def test_a_file_the_person_has_is_named_by_path(self):
        args = qwen4_family.control_vector_args("alesha-nht", "/models/qwen4/cvec.gguf")
        self.assertEqual(args[1], "/models/qwen4/cvec.gguf:1")

    def test_an_unknown_key_is_not_invented(self):
        self.assertIsNone(qwen4_family.control_vector_args("nope"))


if __name__ == "__main__":
    unittest.main()
