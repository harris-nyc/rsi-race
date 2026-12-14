"""Untrusted side of the policy boundary. Runs inside the isolated process.

Started fresh for every episode (one task x one initialization seed), so no state can carry
between tasks. Loads policy.py from its own scratch directory, then answers suggest() requests
over stdin/stdout. It never receives file paths to data, only the arrays for the current decision.

Wire format (both directions): 8-byte little-endian length + payload.
  request  payload = JSON header line + b"\n" + concatenated .npy blobs (X_obs, y_obs, X_pend)
  response payload = JSON {"index": int | null, "cpu_s": float, "error": str | null}
"""
import io
import json
import os
import struct
import sys
import time
import traceback


def _read(stream, n):
    buf = b""
    while len(buf) < n:
        chunk = stream.read(n - len(buf))
        if not chunk:
            return None
        buf += chunk
    return buf


def read_msg(stream):
    head = _read(stream, 8)
    if head is None:
        return None
    (n,) = struct.unpack("<Q", head)
    return _read(stream, n)


def write_msg(stream, payload: bytes):
    stream.write(struct.pack("<Q", len(payload)) + payload)
    stream.flush()


def main():
    import numpy as np
    policy_path = sys.argv[1]
    inp, out = sys.stdin.buffer, sys.stdout.buffer
    # Anything the policy prints goes to stderr, never into the protocol stream.
    sys.stdout = sys.stderr
    try:
        import importlib.util
        spec = importlib.util.spec_from_file_location("policy", policy_path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        suggest = mod.suggest
    except Exception:  # noqa: BLE001
        write_msg(out, json.dumps({"index": None, "cpu_s": 0.0,
                                   "error": "import failed:\n" + traceback.format_exc()[-1500:]}).encode())
        return
    write_msg(out, json.dumps({"ready": True}).encode())
    while True:
        msg = read_msg(inp)
        if msg is None:
            return
        nl = msg.index(b"\n")
        hdr = json.loads(msg[:nl])
        bio = io.BytesIO(msg[nl + 1:])
        Xo, yo, Xp = (np.load(bio, allow_pickle=False) for _ in range(3))
        for a in (Xo, yo, Xp):
            a.setflags(write=False)
        t0 = time.process_time()
        err, idx = None, None
        try:
            r = suggest(Xo, yo, Xp, int(hdr["seed"]))
            bad = isinstance(r, (bool, np.bool_)) or not isinstance(r, (int, np.integer))
            idx = None if bad else int(r)
            if idx is None:
                err = f"suggest must return an int row index; got {type(r).__name__} {r!r}"[:300]
        except Exception:  # noqa: BLE001
            err = traceback.format_exc()[-1500:]
        cpu = time.process_time() - t0
        write_msg(out, json.dumps({"index": idx, "cpu_s": cpu, "error": err}).encode())


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    main()
