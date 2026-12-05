#!/usr/bin/env python3
"""Fetch one chunk of ESM-1v member 1's pinned fp32 checkpoint into /opt/model.

Builds of these images die on the machine that builds them in or after any step
that moves about a GiB or more: connections to huggingface.co that open and then
move no bytes, and steps that die silently minutes in. So the checkpoint crosses
the builder in twenty short steps, one 128 MiB byte range of the pinned file per
RUN instruction, each verified against the manifest below before its layer is
committed (the pattern protbert 1.0.3 proved):

- a step that needs nothing finishes in seconds, and one the network stalls
  fails within four minutes, having owed the builder only that much;
- every layer the steps commit is 128 MiB, not 2.6 GB, so no step's diff is
  large enough to be the thing the builder dies on;
- and because these RUN instructions never change between builds, whatever
  a failed build leaves in the builder's layer cache the next build reuses,
  so progress survives a build that dies -- which one long step never could.

The two sources are the Hub and its mirror; each request is a byte range, so
an attempt that already moved bytes before the connection stalled is resumed,
not restarted. The wrapper assembles the twenty parts at load time and checks
the whole file's sha256 before torch sees it, so the checkpoint is pinned
twice: per chunk here, whole at run time.
"""
import hashlib
import os
import socket
import sys
import time
import urllib.error
import urllib.request

MODEL_DIR = os.environ.get("ESM1V_CHUNK_DIR", "/opt/model")  # the override is for testing this script
REVISION = "8bfdb1892536cc77bd0760b9c25ddced2cd0b4c8"

# biohub/esm1v_t33_650M_UR90S_1 @ REVISION, ESM-1v member 1: its whole fp32 checkpoint.
PINNED_SHA256 = "b0c673e144ee21c82ae32485ee5010cac2b82acf1db269a7811aa48162eae0c9"
PINNED_SIZE = 2609603341

SOURCES = [
    ("huggingface.co", "https://huggingface.co/biohub/esm1v_t33_650M_UR90S_1/resolve/%s/pytorch_model.bin" % REVISION),
    ("hf-mirror.com", "https://hf-mirror.com/biohub/esm1v_t33_650M_UR90S_1/resolve/%s/pytorch_model.bin" % REVISION),
]

# One row per RUN step: the byte range of the pinned checkpoint that step
# delivers, and the sha256 it must show before its layer is committed.
CHUNKS = [
    (0, 134217728, "56e83ffebdc861a7a39ea1fa092c68b924d4680a8c1d13e208717b520c324839"),
    (134217728, 134217728, "71a9cc59f6c965a67599024d5ca5af981b61700eb2276e8a31feca988042b6c5"),
    (268435456, 134217728, "371f3b8123bc69dc3dd02055bf0a6ae3fee99133225ea8f2060a506e19d9e308"),
    (402653184, 134217728, "011dff9b86f93252a9ad55740c8c115365d1d2c1af26f13e57f67813a524cac9"),
    (536870912, 134217728, "b400e482bc6f73d000d7dd35294a73ef49100987c069efa9558463cb34093a95"),
    (671088640, 134217728, "3d39580cefc8d20125a7347087d27861728751c1a299eda827221b43562bd4ea"),
    (805306368, 134217728, "93f68d0efec4f0b40dfb576a4490753c73908fb809a36258e5c0c81ed6d1000a"),
    (939524096, 134217728, "f36a34167e591a43a21256b7d2dfafbcf611210d7789beecd9146612f366f93c"),
    (1073741824, 134217728, "007464a8ff75edf8da1d3a6cf4acdc8af6215b5c7f7a912bd282e407a2ad248f"),
    (1207959552, 134217728, "509a76bf28c62771a93122e3f55bd54dd9a36ea32b4e26c884bf825d161c2d71"),
    (1342177280, 134217728, "3af9174141002c333e57add4591ac5b6585b1cd21d10b96ff85097c661be6555"),
    (1476395008, 134217728, "91fe8629c0b79091a553f54f1b4f291bea5ee5d825d8d195c09b752d40467907"),
    (1610612736, 134217728, "a12374943566d0272d98f72a9f02729c4573331d3e990d52f77cacc4c4ee8277"),
    (1744830464, 134217728, "9cc114efaa26dd9196d516b1031ea7a4173b3fd9816034a06791af54e6f22bb3"),
    (1879048192, 134217728, "ddbb36c7add5fac1e84d43c88c2d2b8a9bc97844d05aa3a422a6317b70c2a483"),
    (2013265920, 134217728, "d34b5de0e06e80fbf888ffa7fad56de34621b8e47cbe6ff3d500075540d95724"),
    (2147483648, 134217728, "bc011323de7298678630b134363b12cb30052a4397f8732179b1421b5b46eda2"),
    (2281701376, 134217728, "3980fb765e75072b926892c7b0fe12269255d1ecc4019a6da6d43265cec4197f"),
    (2415919104, 134217728, "1b1cdd20bf3214d3ff356e17c6c905b68d3df76ff1fa6d7f68a0d02116f79e00"),
    (2550136832, 59466509, "7110b486d54e79cc00f23eee820e30466a72a7b04424693f7ada13f557e1b1a5"),
]

READ_TIMEOUT_S = 20    # a read that moves no bytes for this long is a stalled connection
STEP_DEADLINE_S = 240  # this step fails, having owed the builder only this much
BLOCK = 1 << 20


def log(message):
    print("[fetch_chunk %s] %s" % (time.strftime("%H:%M:%S"), message), file=sys.stderr, flush=True)


def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(4 * BLOCK), b""):
            h.update(block)
    return h.hexdigest()


def note_source():
    with open(os.path.join(MODEL_DIR, ".weights_source"), "w") as f:
        f.write("biohub/esm1v_t33_650M_UR90S_1 @ %s\n"
                "fp32 pytorch_model.bin sha256 %s\n"
                "shipped as twenty verified 128 MiB chunks; the wrapper assembles them at load\n"
                % (REVISION, PINNED_SHA256))


def fetch_once(name, url, start, length, want, target):
    """One ranged attempt from one source. True when target holds the pinned chunk."""
    have = os.path.getsize(target) if os.path.exists(target) else 0
    if have > length:
        log("%s: %d bytes held is past the chunk's %d; starting over" % (name, have, length))
        os.remove(target)
        have = 0
    end = start + length - 1
    headers = {"User-Agent": "brineylab-toolshed-esm1v-650m-1-build",
               "Range": "bytes=%d-%d" % (start + have, end)}
    req = urllib.request.Request(url, headers=headers)
    began = time.monotonic()
    with urllib.request.urlopen(req, timeout=READ_TIMEOUT_S) as r:
        if r.status != 206:
            log("%s: a range request came back HTTP %s, not 206" % (name, r.status))
            return False
        content_range = r.headers.get("Content-Range", "")
        if not content_range.startswith("bytes %d-" % (start + have)):
            log("%s: served %r, not the range asked for" % (name, content_range))
            return False
        log("%s: chunk bytes %d-%d, %d already held, content-length %s"
            % (name, start + have, end, have, r.headers.get("Content-Length")))
        with open(target, "ab" if have else "wb") as f:
            while True:
                block = r.read(BLOCK)
                if not block:
                    break
                f.write(block)
                have += len(block)
    got = os.path.getsize(target)
    if got != length:
        log("%s: %d of %d bytes; the connection ended early" % (name, got, length))
        return False
    digest = sha256_of(target)
    if digest != want:
        log("%s: the chunk hashes to %s, not the pinned %s; refetching it from byte 0" % (name, digest, want))
        os.remove(target)
        return False
    log("%s: chunk delivered and verified in %.1f s" % (name, time.monotonic() - began))
    return True


def fetch(index):
    start, length, want = CHUNKS[index]
    target = os.path.join(MODEL_DIR, "pytorch_model.bin.part%02d" % index)

    if os.path.exists(target):
        size = os.path.getsize(target)
        if size == length and sha256_of(target) == want:
            log("chunk %d already holds its pinned %d bytes; nothing to do" % (index, length))
            return True
        if size >= length:
            log("chunk %d's file holds all %d of its bytes but not the pinned ones; refetching it"
                % (index, size))
            os.remove(target)
        else:
            log("chunk %d's file holds %d of %d bytes; the next attempt resumes from there"
                % (index, size, length))

    os.makedirs(MODEL_DIR, exist_ok=True)
    deadline = time.monotonic() + STEP_DEADLINE_S
    attempt = 0
    while time.monotonic() < deadline:
        name, url = SOURCES[attempt % len(SOURCES)]
        attempt += 1
        try:
            if fetch_once(name, url, start, length, want, target):
                if index == len(CHUNKS) - 1:
                    note_source()
                return True
        except (urllib.error.HTTPError, urllib.error.URLError, socket.timeout,
                TimeoutError, ConnectionError, OSError) as e:
            log("%s: attempt %d failed: %s: %s" % (name, attempt, type(e).__name__, e))
    log("FATAL: chunk %d (%d bytes at offset %d) not delivered in %d s"
        % (index, length, start, STEP_DEADLINE_S))
    return False


def main():
    if len(sys.argv) != 2:
        log("usage: fetch_chunk.py <index 0-%d>" % (len(CHUNKS) - 1))
        return 2
    try:
        index = int(sys.argv[1])
    except ValueError:
        log("the chunk index is not a number: %r" % sys.argv[1])
        return 2
    if not 0 <= index < len(CHUNKS):
        log("chunk index %s is outside 0-%d" % (sys.argv[1], len(CHUNKS) - 1))
        return 2
    total = sum(row[1] for row in CHUNKS)
    if total != PINNED_SIZE:
        log("FATAL: the manifest's chunks hold %d bytes, not the pinned %d" % (total, PINNED_SIZE))
        return 1
    log("python %s; chunk %d of %d: %d bytes at offset %d"
        % (sys.version.split()[0], index, len(CHUNKS), CHUNKS[index][1], CHUNKS[index][0]))
    return 0 if fetch(index) else 1


if __name__ == "__main__":
    sys.exit(main())
