"""Reads a checkpoint written by lbm-io from the description of the format alone.

    python check_chk.py FILE.chk

Standard library only. Checks the 40-byte preamble, the header checksum, the section
table and the CRC-32 of every section, then prints the header and the CRC-32 it
computed for each section as one line of JSON. Exits with 1 and "FAIL: ..." on a
mismatch.
"""

import json
import os
import struct
import sys
import zlib

SIZES = {"u8": 1, "utf8": 1, "i32": 4, "u32": 4, "f32": 4, "i64": 8, "u64": 8, "f64": 8}


def fail(message):
    print("FAIL: " + message)
    sys.exit(1)


def main():
    if len(sys.argv) != 2:
        print(__doc__)
        sys.exit(2)
    path = sys.argv[1]
    size = os.path.getsize(path)
    with open(path, "rb") as f:
        magic, version, capacity, header_len, header_crc, reserved, file_len = struct.unpack(
            "<8sIIQIIQ", f.read(40)
        )
        if magic != b"LBMCHKPT":
            fail("magic is %r" % magic)
        if version != 1:
            fail("version %d" % version)
        if reserved != 0:
            fail("reserved field is %d" % reserved)
        if file_len != size:
            fail("header says %d bytes, the file has %d" % (file_len, size))
        if not 0 < header_len <= capacity:
            fail("header length %d, capacity %d" % (header_len, capacity))
        if (40 + capacity) % 4096 != 0:
            fail("the header region ends at %d, not on a 4096-byte boundary" % (40 + capacity))
        text = f.read(header_len)
        if zlib.crc32(text) != header_crc:
            fail("header checksum")
        if f.read(capacity - header_len).strip(b" ") != b"":
            fail("the header padding is not spaces")
        header = json.loads(text)
        if header["format"] != "lbm-checkpoint" or header["version"] != 1:
            fail("format %r version %r" % (header["format"], header["version"]))
        if struct.unpack("<d", struct.pack("<Q", header["time_bits"]))[0] != header["time"]:
            fail("time and time_bits disagree")

        end = 40 + capacity
        sections = []
        for section in header["sections"]:
            if section["offset"] % 4096 != 0 or section["offset"] < end:
                fail("section %s starts at %d" % (section["name"], section["offset"]))
            if section["bytes"] != section["count"] * SIZES[section["dtype"]]:
                fail("section %s: bytes and count disagree" % section["name"])
            f.seek(section["offset"])
            crc = 0
            left = section["bytes"]
            while left > 0:
                chunk = f.read(min(left, 1 << 22))
                if not chunk:
                    fail("section %s is cut short" % section["name"])
                crc = zlib.crc32(chunk, crc)
                left -= len(chunk)
            if crc != section["crc32"]:
                fail("section %s: CRC-32 is %08x, header says %08x" % (section["name"], crc, section["crc32"]))
            end = section["offset"] + section["bytes"]
            sections.append({"name": section["name"], "dtype": section["dtype"], "count": section["count"], "crc32": crc})
        if end != size:
            fail("the last section ends at %d, the file has %d bytes" % (end, size))
    print(json.dumps({"ok": True, "step": header["step"], "time": header["time"], "meta": header["meta"], "sections": sections}))


if __name__ == "__main__":
    main()
