#!/usr/bin/env python3
"""Parallel ranged HTTPS downloader with size + SHA-256 verification (stdlib only).

Usage: python fetch_file.py <url> <dest> <size_bytes> <sha256> [threads]
"""
from __future__ import annotations
import hashlib, os, sys, threading, time, urllib.request

CHUNK = 32 * 1024 * 1024


def fetch_range(url, start, end, attempts=8):
    last = None
    for a in range(attempts):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "glimmer-turbo-win", "Range": f"bytes={start}-{end}"})
            with urllib.request.urlopen(req, timeout=180) as r:
                data = r.read()
            if len(data) != end - start + 1:
                raise IOError(f"short read {len(data)} != {end - start + 1}")
            return data
        except Exception as e:
            last = e
            time.sleep(min(2 ** a, 15))
    raise RuntimeError(f"range {start}-{end} failed: {last}")


def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    if len(sys.argv) < 5:
        print(__doc__)
        return 2
    url, dest, size, sha = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4].lower()
    threads = int(sys.argv[5]) if len(sys.argv) > 5 else 12
    os.makedirs(os.path.dirname(os.path.abspath(dest)), exist_ok=True)
    if os.path.exists(dest) and os.path.getsize(dest) == size and sha256_of(dest) == sha:
        print(f"[skip] {dest} already complete + sha256 OK")
        return 0
    jobs = [(s, min(s + CHUNK - 1, size - 1)) for s in range(0, size, CHUNK)]
    lock = threading.Lock()
    done = [0]
    started = time.time()
    with open(dest, "wb") as f:
        f.truncate(size)

    def worker():
        while True:
            with lock:
                if not jobs:
                    return
                s, e = jobs.pop()
            data = fetch_range(url, s, e)
            with open(dest, "r+b") as f:
                f.seek(s)
                f.write(data)
            with lock:
                done[0] += len(data)
                if done[0] % (256 << 20) < len(data):
                    dt = max(time.time() - started, 0.001)
                    print(f"[{os.path.basename(dest)}] {done[0]/1e9:.2f}/{size/1e9:.2f} GB ({done[0]/dt/1e6:.1f} MB/s)", flush=True)

    ts = [threading.Thread(target=worker, daemon=True) for _ in range(threads)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    if os.path.getsize(dest) != size:
        print(f"[fail] size {os.path.getsize(dest)} != {size}")
        return 1
    got = sha256_of(dest)
    if got != sha:
        print(f"[fail] sha256 mismatch: expected {sha} got {got}")
        return 1
    print(f"[ok] {dest} {size} B sha256 OK in {time.time() - started:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
