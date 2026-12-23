"""Harmless fixtures. Nothing here is ever unpickled."""
import io, json, pickle, struct, tempfile, zipfile, collections
from pathlib import Path
import scanner as sc


def st(path, header, data):
    raw = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(raw)) + raw + data)


class Echo:
    def __reduce__(self):
        import os
        return (os.system, ("echo dragon-test",))


import sys, types

head = types.ModuleType("ultralytics.nn.modules.head")


class Detect:
    def forward(self):
        pass


Detect.__module__ = head.__name__
head.Detect = Detect
sys.modules[head.__name__] = head  # stand-in so the fixture can be pickled
for parent in ("ultralytics", "ultralytics.nn", "ultralytics.nn.modules"):
    sys.modules[parent] = types.ModuleType(parent)
sys.modules["ultralytics"].nn = sys.modules["ultralytics.nn"]
sys.modules["ultralytics.nn"].modules = sys.modules["ultralytics.nn.modules"]
sys.modules["ultralytics.nn.modules"].head = head


class Get:
    def __init__(self, obj, name):
        self.args = (obj, name)

    def __reduce__(self):
        return (getattr, self.args)


def pb(number, payload):
    """Tiny protobuf encoder for length-delimited fields."""
    def varint(n):
        out = bytearray()
        while True:
            out.append(n & 0x7F | (0x80 if n > 0x7F else 0))
            n >>= 7
            if not n:
                return bytes(out)
    if isinstance(payload, str):
        payload = payload.encode()
    return varint(number << 3 | 2) + varint(len(payload)) + payload


def onnx_bytes(location=None, domain=""):
    node = pb(4, "Identity") + (pb(7, domain) if domain else b"")
    graph = pb(1, node)
    if location:
        graph += pb(5, pb(13, pb(1, "location") + pb(2, location)))
    return pb(7, graph)


def main():
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp) / "models"; d.mkdir()
        good = {"w": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]}}
        st(d / "good.safetensors", good, b"\0" * 8)
        st(d / "trailing.safetensors", good, b"\0" * 20)
        # Real files whose header length happens to mimic pickle or zip bytes.
        for n, length in (("len80", 0x0180), ("len8002", 0x0280), ("lenPK", 0x4B50)):
            raw = json.dumps(good).encode().ljust(length)
            (d / f"{n}.safetensors").write_bytes(struct.pack("<Q", len(raw)) + raw + b"\0" * 8)
        (d / "w.data").write_bytes(b"\0" * 4)
        for n, kw in (("plain", {}), ("external", {"location": "w.data"}),
                      ("missing", {"location": "gone.data"}), ("custom", {"domain": "evil.ops"}),
                      ("climbs", {"location": "../../secret.txt"}),
                      ("absolute", {"location": "C:\\Users\\x"})):
            (d / f"{n}.onnx").write_bytes(onnx_bytes(**kw))
        (d / "cut.onnx").write_bytes(onnx_bytes()[:-3])
        (d / "pickled.onnx").write_bytes(pickle.dumps({"a": 1}))
        (d / "disguised.safetensors").write_bytes(pickle.dumps({"a": 1}))
        plain = collections.OrderedDict(a=1)
        (d / "plain.pt").write_bytes(pickle.dumps(plain, protocol=2))
        for proto in (0, 2, 4, 5):
            (d / f"echo{proto}.ckpt").write_bytes(pickle.dumps(Echo(), protocol=proto))
        with zipfile.ZipFile(d / "zipped.pth", "w") as z:
            z.writestr("archive/data.pkl", pickle.dumps(Echo(), protocol=2))
        (d / "second.pkl").write_bytes(pickle.dumps(plain) + pickle.dumps(Echo()))
        (d / "broken.pkl").write_bytes(pickle.dumps(Echo(), protocol=2)[:-1] + b"\xff")
        (d / "oddstart.bin").write_bytes(b"N0" + pickle.dumps(Echo(), protocol=0))
        for proto in (2, 4):
            (d / f"seg{proto}.pt").write_bytes(pickle.dumps(Get(Detect, "forward"), protocol=proto))
            (d / f"sneaky{proto}.pt").write_bytes(pickle.dumps(
                [Get(Detect, "forward"), Get(Detect, "__class__")], protocol=proto))
        (d / "passed.pt").write_bytes(pickle.dumps([getattr], protocol=2))
        try:
            import torch
            torch.save({"w": torch.zeros(2)}, d / "torch_new.pt")
            torch.save({"w": torch.zeros(2)}, d / "torch_old.pt", _use_new_zipfile_serialization=False)
            torch.save({"w": torch.zeros(2)}, d / "torch_old4.pt", pickle_protocol=4,
                       _use_new_zipfile_serialization=False)
        except ImportError:
            print("torch not installed: skipping real torch.save checks")

        results = {Path(r.path).name: r for r in map(sc.scan_file, sc.find_models([str(d)]))}
        for n, r in results.items():
            print(f"{r.status:9} {n:24} {'; '.join(r.reasons)}")
        expect = {"plain.onnx": "OK", "external.onnx": "OK", "missing.onnx": "REVIEW",
                  "custom.onnx": "REVIEW", "climbs.onnx": "DANGER", "absolute.onnx": "DANGER",
                  "cut.onnx": "REVIEW", "pickled.onnx": "DANGER",
                  "good.safetensors": "OK", "len80.safetensors": "OK",
                  "len8002.safetensors": "OK", "lenPK.safetensors": "OK", "plain.pt": "OK", "trailing.safetensors": "REVIEW",
                  "disguised.safetensors": "DANGER", "zipped.pth": "DANGER", "second.pkl": "DANGER",
                  "seg2.pt": "REVIEW", "seg4.pt": "REVIEW", "sneaky2.pt": "DANGER",
                  "sneaky4.pt": "DANGER", "passed.pt": "DANGER",
                  "broken.pkl": "DANGER", "oddstart.bin": "DANGER",
                  **{f"echo{p}.ckpt": "DANGER" for p in (0, 2, 4, 5)}}
        for n in ("torch_new.pt", "torch_old.pt", "torch_old4.pt"):
            if n in results:
                expect[n] = "OK"
        for n, s in expect.items():
            assert results[n].status == s, (n, results[n])

        q = str(Path(tmp) / "q")
        bad = [r for r in results.values() if r.status == "DANGER"]
        sc.quarantine(bad, q)
        assert not any(Path(r.path).exists() for r in bad)
        sc.restore_all(q)
        assert all(Path(r.path).exists() for r in bad)
        print("ALL PASSED")


if __name__ == "__main__":
    main()
