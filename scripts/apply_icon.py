"""Apply an exe icon to a PyCrucible-built launcher without corrupting its payload.

PyCrucible appends the project archive after the PE image, terminated by the
7-byte magic b"PYCRUCI" at EOF. Running rcedit directly truncates that overlay
("Invalid magic bytes in footer"). This script:
  1. slices the overlay off (PE sections end -> EOF),
  2. runs rcedit --set-icon on the bare PE,
  3. re-appends the overlay byte-for-byte,
  4. verifies the footer magic is back at EOF.
Usage: python scripts/apply_icon.py <exe> <icon.ico> <rcedit-x64.exe>
"""
import pathlib
import struct
import subprocess
import sys


def overlay_start(data: bytes) -> int:
    pe = struct.unpack_from("<I", data, 0x3C)[0]
    nsec = struct.unpack_from("<H", data, pe + 6)[0]
    optsz = struct.unpack_from("<H", data, pe + 20)[0]
    end = 0
    for i in range(nsec):
        off = pe + 24 + optsz + i * 40
        rawsz, rawptr = struct.unpack_from("<II", data, off + 16)
        end = max(end, rawptr + rawsz)
    return end


def main() -> int:
    exe = pathlib.Path(sys.argv[1])
    icon = pathlib.Path(sys.argv[2])
    rcedit = pathlib.Path(sys.argv[3])
    data = exe.read_bytes()
    if not data.endswith(b"PYCRUCI"):
        print(f"no PYCRUCI footer on {exe} — not a PyCrucible binary?", file=sys.stderr)
        return 1
    start = overlay_start(data)
    overlay = data[start:]
    print(f"overlay: {len(overlay)} bytes at {start}")
    exe.write_bytes(data[:start])
    subprocess.run([str(rcedit), str(exe), "--set-icon", str(icon)], check=True)
    with open(exe, "ab") as f:
        f.write(overlay)
    tail = exe.read_bytes()[-7:]
    if tail != b"PYCRUCI":
        print(f"footer check failed: {tail!r}", file=sys.stderr)
        return 1
    print(f"icon applied to {exe} (footer verified)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
