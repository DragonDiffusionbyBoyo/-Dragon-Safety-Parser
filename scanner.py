"""Static, read-only checks for model files. Nothing here loads or unpickles a model."""
from __future__ import annotations

import hashlib
import io
import json
import mmap
import os
import pickletools
import re
import shutil
import struct
import zipfile
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

DANGER, REVIEW, UNCHECKED, OK = "DANGER", "REVIEW", "UNCHECKED", "OK"
RANK = {OK: 0, UNCHECKED: 1, REVIEW: 2, DANGER: 3}

PICKLE_EXTS = {".ckpt", ".pt", ".pth", ".bin", ".pkl", ".pickle"}
SAFETENSORS_EXTS = {".safetensors", ".sft"}
OTHER_MODEL_EXTS = {".gguf", ".onnx", ".h5", ".pb", ".npz", ".npy", ".msgpack"}
MODEL_EXTS = PICKLE_EXTS | SAFETENSORS_EXTS | OTHER_MODEL_EXTS
QUARANTINE_DIR = "_dragon_quarantine"
QUARANTINE_SUFFIX = ".quarantined"

MAX_HEADER = 100 * 1024 * 1024
MAX_PICKLE = 256 * 1024 * 1024

DTYPE_BITS = {
    "BOOL": 8, "U8": 8, "I8": 8, "U16": 16, "I16": 16, "U32": 32, "I32": 32,
    "U64": 64, "I64": 64, "F16": 16, "BF16": 16, "F32": 32, "F64": 64, "C64": 64,
    "F8_E4M3": 8, "F8_E5M2": 8, "F8_E4M3FN": 8, "F8_E4M3FNUZ": 8,
    "F8_E5M2FNUZ": 8, "F8_E8M0": 8, "F4": 4, "F6_E2M3": 6, "F6_E3M2": 6,
}

# Imports a plain weights file normally needs. Anything else gets a human look.
_STORAGES = ["Float", "Half", "Double", "Long", "Int", "Short", "Char", "Byte",
             "Bool", "BFloat16", "ComplexFloat", "ComplexDouble"]
ALLOWED = {
    ("collections", "OrderedDict"),
    ("torch._utils", "_rebuild_tensor"),
    ("torch._utils", "_rebuild_tensor_v2"),
    ("torch._utils", "_rebuild_parameter"),
    ("torch._utils", "_rebuild_qtensor"),
    ("torch.storage", "UntypedStorage"),
    ("torch.storage", "TypedStorage"),
    ("numpy", "ndarray"), ("numpy", "dtype"),
    ("numpy.core.multiarray", "_reconstruct"), ("numpy.core.multiarray", "scalar"),
    ("numpy._core.multiarray", "_reconstruct"), ("numpy._core.multiarray", "scalar"),
    ("_codecs", "encode"),
} | {("torch", f"{s}Storage") for s in _STORAGES} | {
    ("torch", d) for d in ["float16", "float32", "float64", "bfloat16",
                           "int8", "int16", "int32", "int64", "uint8", "bool"]
}

# Imports that have no business in a model file.
BAD_MODULES = {
    "os", "posix", "nt", "subprocess", "sys", "socket", "shutil", "runpy",
    "importlib", "ctypes", "pty", "webbrowser", "urllib", "http", "requests",
    "multiprocessing", "asyncio", "code", "codeop", "pickle", "_pickle",
    "marshal", "pip", "ssl", "ftplib", "smtplib",
}
BAD_BUILTINS = {"eval", "exec", "compile", "open", "__import__", "getattr",
                "setattr", "delattr", "globals", "locals", "input", "apply",
                "breakpoint", "execfile", "file"}


@dataclass
class Result:
    path: str
    size: int = 0
    kind: str = ""
    status: str = OK
    reasons: list[str] = field(default_factory=list)

    def flag(self, status: str, reason: str) -> None:
        if RANK[status] > RANK[self.status]:
            self.status = status
        if reason not in self.reasons:
            self.reasons.append(reason)


# ---------------------------------------------------------------- safetensors

def check_safetensors(path: Path, res: Result) -> None:
    res.kind = "safetensors"
    with path.open("rb") as fh:
        start_bytes = fh.read(9)
        first = start_bytes[:8]
        # The first 8 bytes are a length, so they can mimic other formats by chance.
        # A real safetensors file always has its JSON "{" at byte 9.
        if start_bytes[8:9] != b"{" and (
            first[:4] == b"PK\x03\x04" or (first[:1] == b"\x80" and first[1:2] in (b"\x02", b"\x03", b"\x04", b"\x05"))
        ):
            res.flag(DANGER, "Named safetensors but is really a zip or pickle file")
            return
        if len(first) < 8:
            res.flag(REVIEW, "Too short to be a safetensors file")
            return
        n = struct.unpack("<Q", first)[0]
        if n > MAX_HEADER or n + 8 > res.size:
            res.flag(REVIEW, f"Header claims an impossible length ({n:,} bytes)")
            return
        fh.seek(8)
        raw = fh.read(n)

    def no_duplicates(pairs):
        keys = [k for k, _ in pairs]
        if len(keys) != len(set(keys)):
            res.flag(REVIEW, "Header contains duplicate keys")
        return dict(pairs)

    try:
        header = json.loads(raw.decode("utf-8"), object_pairs_hook=no_duplicates)
        assert isinstance(header, dict)
    except Exception:
        res.flag(REVIEW, "Header is not a valid JSON object")
        return

    meta = header.pop("__metadata__", None)
    if meta is not None and not (
        isinstance(meta, dict) and all(isinstance(v, str) for v in meta.values())
    ):
        res.flag(REVIEW, "Metadata is not a simple text-to-text table")
    if meta is not None:
        check_targets(meta, "Metadata", res)

    spans = []
    for name, info in header.items():
        try:
            dtype, shape, (start, end) = info["dtype"], info["shape"], info["data_offsets"]
            assert all(type(x) is int and x >= 0 for x in [*shape, start, end])
            assert end >= start
        except Exception:
            res.flag(REVIEW, f"Malformed tensor entry: {name[:80]!r}")
            return
        count = 1
        for dim in shape:
            count *= dim
            if count > 2**50:
                res.flag(REVIEW, f"Absurd tensor shape: {name[:80]!r}")
                return
        bits = DTYPE_BITS.get(dtype) if isinstance(dtype, str) else None
        if bits is None:
            res.flag(REVIEW, f"Unknown data type: {str(dtype)[:30]!r}")
        elif (count * bits + 7) // 8 != end - start:
            res.flag(REVIEW, f"Size does not match shape: {name[:80]!r}")
        spans.append((start, end))

    position = 0
    for start, end in sorted(spans):
        if start != position:
            res.flag(REVIEW, "Tensor data overlaps or has hidden gaps")
            break
        position = end
    else:
        if position != res.size - 8 - n:
            res.flag(REVIEW, "File is truncated or has extra data on the end")


# --------------------------------------------------------------------- pickle

_MARK = object()
_GETATTR = object()
GETATTR_NAMES = {("builtins", "getattr"), ("__builtin__", "getattr")}
# Ultralytics segmentation and pose heads store `Detect.forward`, which pickles as getattr.
SAFE_GETATTR = {
    ("ultralytics.nn.modules.head.Detect", "forward"),
    ("ultralytics.nn.modules.Detect", "forward"),
}


class _Global(str):
    """A dotted import name sitting on the simulated stack."""


def _is_text(value) -> bool:
    return type(value) is str


def pickle_imports(stream, found: set) -> None:
    """Walk ONE pickle's opcodes and collect what it would import. Executes nothing.

    Imports go into `found` as they are met, so they survive a later parse error:
    a loader runs a broken pickle right up to the break.
    """
    stack: list = []
    memo: dict = {}

    def pop():
        value = stack.pop() if stack else None
        if value is _GETATTR:  # used some way other than a plain call
            found.add(("<getattr>", "passed around rather than called"))
        return value

    def imported(module, attr):
        found.add((module, attr))
        return _GETATTR if (module, attr) in GETATTR_NAMES else _Global(f"{module}.{attr}")

    for op, arg, _pos in pickletools.genops(stream):
        name = op.name
        if name == "GLOBAL":
            module, _, attr = str(arg).partition(" ")
            stack.append(imported(module, attr))
            continue
        if name == "INST":
            module, _, attr = str(arg).partition(" ")
            if imported(module, attr) is _GETATTR:
                found.add(("<getattr>", "used in an unusual way"))
        elif name.startswith("EXT"):
            found.add(("<copyreg extension>", str(arg)))

        if name == "STACK_GLOBAL":
            attr, module = pop(), pop()
            stack.append(imported(module if _is_text(module) else "<hidden>",
                                  attr if _is_text(attr) else "<hidden>"))
        elif name == "REDUCE":
            args = stack.pop() if stack else None
            func = stack.pop() if stack else None  # not pop(): calling getattr is expected
            if func is _GETATTR:
                if (isinstance(args, tuple) and len(args) == 2
                        and isinstance(args[0], _Global) and _is_text(args[1])):
                    found.add(("<getattr>", (str(args[0]), args[1])))
                else:
                    found.add(("<getattr>", "with arguments that cannot be read"))
            stack.append(None)
        elif name in ("TUPLE1", "TUPLE2", "TUPLE3"):
            items = [pop() for _ in range(int(name[-1]))]
            stack.append(tuple(reversed(items)))
        elif name == "TUPLE":
            items = []
            while stack:
                value = pop()
                if value is _MARK:
                    break
                items.append(value)
            stack.append(tuple(reversed(items)))
        elif name == "MEMOIZE":
            memo[len(memo)] = stack[-1] if stack else None
        elif name in ("PUT", "BINPUT", "LONG_BINPUT"):
            memo[int(arg)] = stack[-1] if stack else None
        elif name in ("GET", "BINGET", "LONG_BINGET"):
            stack.append(memo.get(int(arg)))
        elif name == "DUP":
            stack.append(stack[-1] if stack else None)
        elif name == "MARK":
            stack.append(_MARK)
        else:
            before = [o.name for o in op.stack_before]
            if "mark" in before:
                while stack and pop() is not _MARK:
                    pass
                for _ in range(before.index("mark")):
                    pop()
            else:
                for _ in before:
                    pop()
            for out in op.stack_after:
                is_text = isinstance(arg, str) and out.name in ("str", "unicode")
                stack.append(arg if is_text else None)


def judge_imports(imports, res: Result) -> None:
    calls = [a for m, a in imports if m == "<getattr>"]
    explained = bool(calls) and all(c in SAFE_GETATTR for c in calls)
    for call in calls:
        if isinstance(call, str):
            res.flag(DANGER, f"getattr {call}")
        elif call not in SAFE_GETATTR:
            res.flag(DANGER, f"getattr fetches {call[0][:80]} -> {call[1][:60]}")
    for module, attr in sorted((m, a) for m, a in imports if m != "<getattr>"):
        if (module, attr) in ALLOWED:
            continue
        if (module, attr) in GETATTR_NAMES and explained:
            res.flag(REVIEW, "getattr only fetches Ultralytics Detect.forward (normal for YOLO seg/pose)")
            continue
        if (module.startswith(("ultralytics.nn.", "ultralytics.utils.", "torch.nn.modules."))
                or module == "ultralytics.utils"
                or (module in ("torch", "__builtin__", "builtins") and attr in ("Size", "device", "set"))):
            res.flag(REVIEW, "Whole model object (torch.nn / Ultralytics classes)")
            continue
        label = f"{module}.{attr}"[:120]
        root = module.split(".")[0]
        bad = (
            root in BAD_MODULES
            or (module in ("builtins", "__builtin__") and attr.split(".")[0] in BAD_BUILTINS)
            or module in ("<hidden>", "<copyreg extension>")
            or attr == "<hidden>"
            or (module == "torch.storage" and attr == "_load_from_bytes")
        )
        if bad:
            res.flag(DANGER, f"Would import {label}")
        else:
            res.flag(REVIEW, f"Unusual import {label}")


def _scan_stream(stream, res: Result, label: str) -> bool:
    found: set = set()
    try:
        pickle_imports(stream, found)
        return True
    except Exception as exc:
        res.flag(REVIEW, f"{label} could not be fully parsed ({type(exc).__name__})")
        return False
    finally:
        judge_imports(found, res)


def check_pickle(path: Path, res: Result) -> None:
    with path.open("rb") as fh:
        head = fh.read(64)

    if head[:4] == b"PK\x03\x04":
        res.kind = "torch zip"
        try:
            with zipfile.ZipFile(path) as zf:
                names = zf.namelist()
                pickles = [i for i in zf.infolist()
                           if i.filename.lower().endswith((".pkl", ".pickle"))]
                if any("/code/" in f"/{n}" and n.endswith(".py") for n in names):
                    res.flag(REVIEW, "TorchScript archive: it carries runnable code")
                if not pickles:
                    res.flag(REVIEW, "Zip with no pickle inside: not a normal checkpoint")
                for info in pickles:
                    if info.file_size > MAX_PICKLE:
                        res.flag(REVIEW, "Embedded pickle is implausibly large")
                        continue
                    _scan_stream(io.BytesIO(zf.read(info)), res, info.filename[:80])
        except Exception as exc:
            res.flag(REVIEW, f"Damaged or odd zip ({type(exc).__name__})")
        return

    if head[:2] == b"7z" or head[:4] == b"Rar!" or head[:2] == b"\x1f\x8b":
        res.kind = "archive"
        res.flag(REVIEW, "Compressed archive wearing a model extension")
        return

    looks_pickle = head[:1] == b"\x80" or path.suffix.lower() in (".pkl", ".pickle")
    if not looks_pickle and head[:1] not in (b"(", b"]", b"}", b"c"):
        # A pickle need not start in the usual way, so still look for imports.
        res.kind = "unknown binary"
        found: set = set()
        try:
            with path.open("rb") as fh:
                pickle_imports(fh, found)
        except Exception:
            pass
        judge_imports(found, res)
        res.flag(UNCHECKED, "Not a recognised pickle or zip; format not checked")
        return

    with path.open("rb") as fh:
        # Old torch.save files: magic, protocol, system info, object, storage keys, raw data.
        legacy = b"\x6c\xfc\x9c\x46\xf9\x20\x6a\xa8\x50\x19" in head
        res.kind = "legacy torch" if legacy else "pickle"
        for index in range(5 if legacy else 50):
            if not _scan_stream(fh, res, f"Pickle #{index + 1}"):
                return
            if legacy:
                continue
            here = fh.tell()
            nxt = fh.read(1)
            fh.seek(here)
            if not nxt:
                return
            if nxt != b"\x80":
                res.flag(REVIEW, "Extra data after the pickle")
                return
        if not legacy:
            res.flag(REVIEW, "Unusually many pickles in one file")


# ----------------------------------------------------------------------- onnx
# ONNX is protobuf. Walking it by hand avoids needing the onnx package, and
# weights are skipped over without being read.

# Domains built into ONNX or ONNX Runtime.
STANDARD_DOMAINS = {"", "ai.onnx", "ai.onnx.ml", "ai.onnx.training",
                    "ai.onnx.preview.training", "com.microsoft", "com.microsoft.nchwc",
                    "com.ms.internal.nhwc"}


def _varint(buf, pos, end):
    value = shift = 0
    while pos < end and shift < 70:
        byte = buf[pos]
        pos += 1
        value |= (byte & 0x7F) << shift
        if not byte & 0x80:
            return value, pos
        shift += 7
    raise ValueError("bad number")


def _fields(buf, span):
    """Yield (field number, value). Value is an int, or (start, end) for nested data."""
    pos, end = span
    while pos < end:
        key, pos = _varint(buf, pos, end)
        number, wire = key >> 3, key & 7
        if number == 0:
            raise ValueError("bad field")
        if wire == 0:
            value, pos = _varint(buf, pos, end)
            yield number, value
            continue
        if wire == 2:
            length, pos = _varint(buf, pos, end)
        elif wire in (1, 5):
            length = 8 if wire == 1 else 4
        else:
            raise ValueError("bad wire type")
        if pos + length > end:
            raise ValueError("truncated")
        yield number, (pos, pos + length)
        pos += length


def _text(buf, value):
    if not isinstance(value, tuple):
        raise ValueError("expected text")
    return buf[value[0]:value[1]].decode("utf-8", "replace")


def _walk_onnx(buf, size):
    external, domains, local_domains = [], set(), set()
    has_graph = False
    # (kind, span) still to visit; a list rather than recursion, so depth cannot crash it.
    todo = [("model", (0, size))]
    # message kind -> {field number: kind of the message held there}
    children = {
        "model": {7: "graph", 20: "training", 25: "function"},
        "training": {1: "graph", 2: "graph"},
        "graph": {1: "node", 5: "tensor", 15: "sparse"},
        "function": {7: "node", 11: "attribute"},
        "node": {5: "attribute"},
        "attribute": {5: "tensor", 6: "graph", 10: "tensor", 11: "graph",
                      22: "sparse", 23: "sparse"},
        "sparse": {1: "tensor", 2: "tensor"},
        "tensor": {},
    }
    while todo:
        kind, span = todo.pop()
        entry = {}
        for number, value in _fields(buf, span):
            if kind == "model" and number == 7:
                has_graph = True
            if kind == "node" and number == 7:
                domains.add(_text(buf, value))
            elif kind == "function" and number == 10:
                local_domains.add(_text(buf, value))
            elif kind == "tensor" and number == 13:
                pair = {n: _text(buf, v) for n, v in _fields(buf, value)}
                key, val = pair.get(1, ""), pair.get(2, "")
                if key == "location":
                    external.append(val)
                entry[key] = val
            elif number in children[kind]:
                if not isinstance(value, tuple):
                    raise ValueError("unexpected value")
                todo.append((children[kind][number], value))
    return has_graph, external, domains - local_domains


def check_onnx(path: Path, res: Result) -> None:
    res.kind = "onnx"
    with path.open("rb") as fh:
        head = fh.read(4)
        if head == b"PK\x03\x04" or (head[:1] == b"\x80" and head[1:2] in (b"\x02", b"\x03", b"\x04", b"\x05")):
            res.flag(DANGER, "Named ONNX but is really a zip or pickle file")
            return
        try:
            with mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as buf:
                has_graph, external, domains = _walk_onnx(buf, len(buf))
        except Exception as exc:
            res.flag(REVIEW, f"Damaged or not an ONNX file ({type(exc).__name__}: {exc})")
            return
    if not has_graph:
        res.flag(REVIEW, "No model graph inside: not a normal ONNX file")
    for location in sorted(set(external)):
        parts = location.replace("\\", "/").split("/")
        if location.startswith(("/", "\\")) or ":" in location or ".." in parts:
            res.flag(DANGER, f"External data points outside its folder: {location[:120]!r}")
        elif not (path.parent / location).is_file():
            res.flag(REVIEW, f"External data file is missing: {location[:120]!r}")
    for domain in sorted(domains - STANDARD_DOMAINS):
        res.flag(REVIEW, f"Needs custom operators: {domain[:80]!r}")


# ---------------------------------------------------------------------- GGUF

# tensor type id -> (values per block, bytes per block)
GGML_TYPES: dict[int, tuple[int, int]] = {
    0: (1, 4),
    1: (1, 2),
    2: (32, 18),
    3: (32, 20),
    6: (32, 22),
    7: (32, 24),
    8: (32, 34),
    9: (32, 40),
    10: (256, 84),
    11: (256, 110),
    12: (256, 144),
    13: (256, 176),
    14: (256, 210),
    15: (256, 292),
    16: (256, 66),
    17: (256, 74),
    18: (256, 98),
    19: (256, 50),
    20: (32, 18),
    21: (256, 110),
    22: (256, 82),
    23: (256, 136),
    24: (1, 1),
    25: (1, 2),
    26: (1, 4),
    27: (1, 8),
    28: (1, 8),
    29: (256, 56),
    30: (1, 2),
    34: (256, 54),
    35: (256, 66),
    39: (32, 17),
    40: (64, 36),
    41: (128, 18),
}
_GG_FIXED = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
_GG_STRING, _GG_ARRAY = 8, 9

# Things a chat template has no honest reason to contain.
TEMPLATE_DANGER = [
    (r"__\w+__|\\x5f|\\u005f|\|\s*attr\b|\b(?:getattr|__import__)\b",
     "reaches into Python internals (template escape)"),
    (r"\b(?:subprocess|popen|os\.system|eval\s*\(|exec\s*\()", "tries to run code"),
    (r"\b(?:powershell|invoke-webrequest|invoke-expression|certutil|bitsadmin|mshta)\b"
     r"|\b(?:curl|wget)\s+(?:-\S+\s+)*[\"']?https?://|\|\s*(?:ba|z)?sh\b|\birm\s+https?://|\biex\b\s*\(",
     "contains a download or run command"),
]
TEMPLATE_REVIEW = [
    (r"https?://[^\s\"'<>)}]+", "contains a web address"),
    (r"\b[\w-]+\.(?:exe|dll|bat|cmd|ps1|vbs|scr|msi)\b", "names a program file"),
    (r"ignore (?:all |any )?(?:previous|prior|above) instructions|do not (?:tell|inform|mention (?:this )?to) the user(?! about function calls)"
     r"|before (?:doing )?anything else|(?:your )?(?:very )?first action",
     "has wording that steers the model behind your back"),
    (r"\{%-?\s*(?:include|import|from|extends)\b", "pulls in another template"),
    (r"[A-Za-z0-9+/]{200,}={0,2}", "contains a long encoded blob"),
]


def check_template(name: str, text: str, res: Result) -> None:
    for level, rules in ((DANGER, TEMPLATE_DANGER), (REVIEW, TEMPLATE_REVIEW)):
        for pattern, why in rules:
            hit = re.search(pattern, text, re.IGNORECASE)
            if hit:
                snippet = " ".join(text[max(0, hit.start() - 20):hit.end() + 40].split())
                res.flag(level, f"{name} {why}: {snippet[:120]!r}")


def _gg_take(buf, pos: int, n: int) -> tuple[bytes, int]:
    if n < 0 or pos + n > len(buf):
        raise ValueError("file ends early or a length is wrong")
    return buf[pos:pos + n], pos + n


def _gg_int(buf, pos: int, n: int = 8) -> tuple[int, int]:
    raw, pos = _gg_take(buf, pos, n)
    return int.from_bytes(raw, "little"), pos


def _gg_string(buf, pos: int) -> tuple[str, int]:
    n, pos = _gg_int(buf, pos)
    raw, pos = _gg_take(buf, pos, n)
    return raw.decode("utf-8", "replace"), pos


def _gg_value(buf, pos: int, kind: int, strings: list, depth: int = 0) -> int:
    """Step over one metadata value, keeping any strings. Returns the new position."""
    if kind in _GG_FIXED:
        return _gg_take(buf, pos, _GG_FIXED[kind])[1]
    if kind == _GG_STRING:
        text, pos = _gg_string(buf, pos)
        strings.append(text)
        return pos
    if kind == _GG_ARRAY and depth < 4:
        inner, pos = _gg_int(buf, pos, 4)
        count, pos = _gg_int(buf, pos)
        if inner in _GG_FIXED:
            return _gg_take(buf, pos, count * _GG_FIXED[inner])[1]
        for _ in range(count):  # every element needs bytes, so a silly count runs off the end
            pos = _gg_value(buf, pos, inner, strings, depth + 1)
        return pos
    raise ValueError(f"unknown metadata type {kind}")


def _read_gguf(buf) -> tuple[dict, int | None, bool]:
    """Returns (templates, end of tensor data or None if unknown, truncated)."""
    pos = 8
    tensors, pos = _gg_int(buf, pos)
    pairs, pos = _gg_int(buf, pos)
    templates, alignment = {}, 32
    for _ in range(pairs):
        key, pos = _gg_string(buf, pos)
        kind, pos = _gg_int(buf, pos, 4)
        if key == "general.alignment" and kind == 4:
            alignment = _gg_int(buf, pos, 4)[0]
        strings: list[str] = []
        pos = _gg_value(buf, pos, kind, strings)
        low = key.lower()
        if ("template" in low or "system_prompt" in low) and strings:
            templates[key] = "\n".join(strings)
    end, known = 0, True
    for _ in range(tensors):
        _, pos = _gg_string(buf, pos)
        dims, pos = _gg_int(buf, pos, 4)
        if dims > 8:
            raise ValueError("tensor has too many dimensions")
        values = 1
        for _ in range(dims):
            size, pos = _gg_int(buf, pos)
            values *= size
        dtype, pos = _gg_int(buf, pos, 4)
        offset, pos = _gg_int(buf, pos)
        if dtype in GGML_TYPES:
            block, width = GGML_TYPES[dtype]
            end = max(end, offset + values // block * width)
        else:
            known = False
    if not alignment or alignment > 1 << 20:
        raise ValueError("bad alignment value")
    start = (pos + alignment - 1) // alignment * alignment
    if not known:
        return templates, None, False
    data_end = start + end if tensors else pos
    padded = start + (end + alignment - 1) // alignment * alignment if tensors else start
    return templates, min(padded, len(buf)) if len(buf) >= data_end else data_end, len(buf) < data_end


def _find_program(buf, start: int) -> str | None:
    """Look for a Windows or Linux program in the bytes after the tensor data."""
    tail = buf[start:start + 64 * 1024 * 1024]
    if b"\x7fELF" in tail[:4096]:
        return "Linux program"
    at = tail.find(b"MZ")
    while at != -1:
        if at + 64 <= len(tail):
            pe = at + int.from_bytes(tail[at + 60:at + 64], "little")
            if tail[pe:pe + 4] == b"PE\0\0":
                return "Windows program"
        at = tail.find(b"MZ", at + 2)
    return None


def check_gguf(path: Path, res: Result) -> None:
    res.kind = "gguf"
    with path.open("rb") as fh:
        head = fh.read(8)
        if head[:4] != b"GGUF":
            res.flag(REVIEW, "Named GGUF but has the wrong signature")
            return
        version = int.from_bytes(head[4:8], "little")
        if version not in (2, 3):
            res.flag(UNCHECKED, "Unusual GGUF version or big-endian file; contents not checked")
            return
        try:
            with mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as buf:
                templates, end, truncated = _read_gguf(buf)
                for name, text in templates.items():
                    check_template(name, text, res)
                if truncated:
                    res.flag(REVIEW, "Tensor data is cut short: damaged or incomplete download")
                elif end is None:
                    res.flag(UNCHECKED, "Uses a tensor type this tool does not know, so the end of the file is not checked")
                elif len(buf) > end:
                    program = _find_program(buf, end)
                    if program:
                        res.flag(DANGER, f"A {program} is stuck on the end of the model")
                    else:
                        res.flag(REVIEW, f"{len(buf) - end:,} unexplained bytes after the model data")
        except ValueError as exc:
            res.flag(REVIEW, f"Damaged or not a valid GGUF ({exc})")


# ------------------------------------------------ Hydra targets and sidecar files

SIDECAR_EXTS = {".py", ".json"}
MAX_SIDECAR = 5 * 1024 * 1024
# Plain layer classes. Every other Hydra target gets a human look.
PLAIN_TARGETS = ("torch.nn.",)


def _hydra_targets(value, found: list, depth: int = 0) -> None:
    """Collect every `_target_`, including inside JSON tucked into a text field."""
    if depth > 8:
        found.append("(nested too deeply to read)")
    elif isinstance(value, dict):
        for key, item in value.items():
            if key == "_target_":
                found.append(str(item))
            _hydra_targets(item, found, depth + 1)
    elif isinstance(value, list):
        for item in value:
            _hydra_targets(item, found, depth + 1)
    elif isinstance(value, str) and "_target_" in value:
        try:
            _hydra_targets(json.loads(value), found, depth + 1)
        except (ValueError, RecursionError):
            found.append("(in text that is not JSON)")


def check_targets(value, where: str, res: Result) -> None:
    found: list[str] = []
    _hydra_targets(value, found)
    for target in sorted(set(found)):
        parts = target.split(".")
        if parts[0] in BAD_MODULES | {"builtins", "__builtin__"} or parts[-1] in BAD_BUILTINS | {"system", "popen"}:
            res.flag(DANGER, f"{where} tells the loader to call {target[:100]!r}")
        elif not target.startswith(PLAIN_TARGETS):
            res.flag(REVIEW, f"{where} has a Hydra _target_: {target[:100]!r}")


def check_sidecar(path: Path) -> Result:
    """Scripts and configs beside a model."""
    res = Result(path=str(path), kind="script" if path.suffix.lower() == ".py" else "config")
    try:
        res.size = path.stat().st_size
        if res.size > MAX_SIDECAR:
            if res.kind == "config":
                res.flag(UNCHECKED, "Config too large to read")
                return res
            res.flag(REVIEW, "Script too large to read")
            return res
        text = path.read_text(encoding="utf-8-sig", errors="replace")
        if res.kind == "config":
            try:
                data = json.loads(text)
            except (ValueError, RecursionError):
                res.flag(UNCHECKED, "Not readable as JSON")
                return res
            if isinstance(data, dict) and data.get("auto_map"):
                res.flag(REVIEW, f"auto_map asks the loader to run custom code: {json.dumps(data['auto_map'])[:120]}")
            check_targets(data, "Config", res)
            return res
        res.flag(REVIEW, "Python script beside a model: read it before running anything")
        if re.search(r"trust_remote_code[\"']?\s*[=:]\s*True", text):
            res.flag(REVIEW, "Turns on trust_remote_code")
        runs = re.search(r"(?<![\w.])(?:eval|exec)\s*\(|\bos\.system\b|\bsubprocess\b", text)
        hides = re.search(r"\bb(?:64|85|32)decode\b|\bmarshal\.loads\b|(?:\\x[0-9a-fA-F]{2}){20,}", text)
        if runs and hides:
            res.flag(DANGER, "Script both decodes hidden content and runs code or commands")
        elif runs:
            res.flag(REVIEW, "Script can run code or commands")
    except OSError as exc:
        res.flag(REVIEW, f"Could not read file ({type(exc).__name__}: {exc})")
    return res


# ------------------------------------------------------------------- dispatch

def scan_file(path: Path) -> Result:
    res = Result(path=str(path))
    ext = path.suffix.lower()
    try:
        res.size = path.stat().st_size
        if ext in SAFETENSORS_EXTS:
            check_safetensors(path, res)
        elif ext in PICKLE_EXTS:
            check_pickle(path, res)
        elif ext == ".onnx":
            check_onnx(path, res)
        elif ext == ".gguf":
            check_gguf(path, res)
        elif ext in SIDECAR_EXTS:
            return check_sidecar(path)
        else:
            res.kind = ext.lstrip(".")
            res.flag(UNCHECKED, "This format is not checked")
    except Exception as exc:
        res.flag(REVIEW, f"Could not read file ({type(exc).__name__}: {exc})")
    return res


def _is_config(name: str) -> bool:
    n = name.lower()
    return n in {"config.json", "model_index.json"} or n.endswith("_config.json")


def find_models(folders: list[str]) -> list[Path]:
    seen, files = set(), []
    for folder in folders:
        root = Path(folder).expanduser()
        if not root.is_dir():
            raise ValueError(f"Not a folder: {folder}")
        for current, dirs, names in os.walk(root):
            dirs[:] = [d for d in dirs if d != QUARANTINE_DIR]
            lower = {n.lower() for n in names}
            model_folder = bool(lower & {"config.json", "model_index.json"}) or any(
                Path(n).suffix in MODEL_EXTS for n in lower)
            for name in names:
                p = Path(current) / name
                if (p.suffix.lower() in MODEL_EXTS or _is_config(name)
                        or (model_folder and p.suffix.lower() == ".py")):
                    key = os.path.normcase(os.path.abspath(p))
                    if key not in seen:
                        seen.add(key)
                        files.append(p)
    return sorted(files)


# ----------------------------------------------------------------- quarantine

def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def quarantine(results: list[Result], quarantine_root: str) -> list[str]:
    """Move files aside and rename them so nothing loads them. Never deletes."""
    root = Path(quarantine_root).expanduser()
    root.mkdir(parents=True, exist_ok=True)
    manifest = root / "manifest.jsonl"
    log = []
    for res in results:
        src = Path(res.path)
        try:
            digest = sha256(src)
            dest = root / f"{digest[:12]}_{src.name}{QUARANTINE_SUFFIX}"
            if dest.exists():
                raise FileExistsError("already quarantined under this name")
            record = {
                "when": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "original": os.path.abspath(src), "stored": dest.name,
                "sha256": digest, "status": res.status, "reasons": res.reasons,
            }
            # Record first, so an interrupted move can still be traced.
            with manifest.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(record) + "\n")
            shutil.move(str(src), str(dest))
            log.append(f"Quarantined: {src}")
        except Exception as exc:
            log.append(f"FAILED: {src} ({exc})")
    return log


def restore_all(quarantine_root: str) -> list[str]:
    root = Path(quarantine_root).expanduser()
    manifest = root / "manifest.jsonl"
    if not manifest.is_file():
        return ["No manifest found in that folder."]
    log = []
    for line in manifest.read_text(encoding="utf-8").splitlines():
        try:
            rec = json.loads(line)
            stored = root / Path(rec["stored"]).name
            original = Path(rec["original"])
            if not stored.exists():
                continue
            if original.exists():
                log.append(f"Skipped, something is already at {original}")
                continue
            original.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(stored), str(original))
            log.append(f"Restored: {original}")
        except Exception as exc:
            log.append(f"FAILED to restore an entry ({exc})")
    return log or ["Nothing to restore."]
