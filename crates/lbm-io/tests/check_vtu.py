"""Reads a .vtu, .vtp or .pvd file written by lbm-io the way a VTK reader does and checks it.

    python check_vtu.py vtu FILE.vtu EXPECT.json
    python check_vtu.py vtp FILE.vtp EXPECT.json
    python check_vtu.py pvd FILE.pvd

Standard library only. The .vtu and .vtp checks do not share any code or table with
the writer: they parse the XML header, follow the offsets into the appended block, read
the UInt64 length or block headers, inflate compressed blocks, and compare sizes,
values and geometry (voxels, triangles) with EXPECT.json, which the test computed
independently. On success it prints one line of JSON and exits with 0; on the first
mismatch it prints "FAIL: ..." and exits with 1.
"""

import json
import os
import struct
import sys
import xml.etree.ElementTree as ET
import zlib

# VTK type name -> (struct code, bytes per element)
TYPES = {
    "Float32": ("f", 4),
    "Float64": ("d", 8),
    "UInt8": ("B", 1),
    "Int32": ("i", 4),
    "UInt32": ("I", 4),
    "Int64": ("q", 8),
}
VTK_VOXEL = 11
MARKER = b'<AppendedData encoding="raw">'
TAIL = b"\n  </AppendedData>\n</VTKFile>\n"


def fail(message):
    print("FAIL: " + message)
    sys.exit(1)


def require(condition, message):
    if not condition:
        fail(message)


def decode(blob, data_start, offset, compressed):
    """Returns (bytes of the array, offset just past it in the appended block)."""
    p = data_start + offset
    if not compressed:
        (n,) = struct.unpack_from("<Q", blob, p)
        start = p + 8
        require(start + n <= len(blob), "raw array runs past the end of the file")
        return blob[start : start + n], offset + 8 + n
    blocks, block_size, last = struct.unpack_from("<3Q", blob, p)
    sizes = struct.unpack_from("<%dQ" % blocks, blob, p + 24)
    q = p + 24 + 8 * blocks
    parts = []
    for i, size in enumerate(sizes):
        raw = zlib.decompress(blob[q : q + size])
        want = block_size if (i < blocks - 1 or last == 0) else last
        require(len(raw) == want, "block %d inflates to %d bytes, header says %d" % (i, len(raw), want))
        parts.append(raw)
        q += size
    return b"".join(parts), q - data_start


def check_vtu(path, expect_path):
    with open(path, "rb") as f:
        blob = f.read()
    with open(expect_path, "r", encoding="utf-8") as f:
        expect = json.load(f)

    at = blob.find(MARKER)
    require(at >= 0, "no <AppendedData encoding=\"raw\"> element")
    under = blob.find(b"_", at + len(MARKER))
    require(under >= 0, "no underscore before the appended data")
    require(blob[at + len(MARKER) : under].strip() == b"", "text between <AppendedData> and the underscore")
    data_start = under + 1
    require(blob.endswith(TAIL), "the file does not end with the closing tags")
    data_end = len(blob) - len(TAIL)

    # The header must be well-formed XML once the binary block is cut out.
    root = ET.fromstring(blob[:at] + MARKER + b"</AppendedData></VTKFile>")
    require(root.tag == "VTKFile", "root element is %s" % root.tag)
    for key, value in (
        ("type", "UnstructuredGrid"),
        ("version", "1.0"),
        ("byte_order", "LittleEndian"),
        ("header_type", "UInt64"),
    ):
        require(root.get(key) == value, "VTKFile %s is %r, expected %r" % (key, root.get(key), value))
    compressed = root.get("compressor") is not None
    if compressed:
        require(root.get("compressor") == "vtkZLibDataCompressor", "unknown compressor")
    require(compressed == expect["compressed"], "compression does not match the request")

    grid = root.find("UnstructuredGrid")
    require(grid is not None, "no UnstructuredGrid element")
    pieces = grid.findall("Piece")
    require(len(pieces) == 1, "expected one Piece, found %d" % len(pieces))
    piece = pieces[0]
    n_points = int(piece.get("NumberOfPoints"))
    n_cells = int(piece.get("NumberOfCells"))
    require(n_points == expect["points"], "NumberOfPoints %d, expected %d" % (n_points, expect["points"]))
    require(n_cells == expect["cells"], "NumberOfCells %d, expected %d" % (n_cells, expect["cells"]))

    # Time and step in the field data.
    field = {}
    field_data = grid.find("FieldData")
    if field_data is not None:
        for array in field_data.findall("DataArray"):
            require(array.get("format") == "ascii", "field data must be ascii")
            require(array.get("NumberOfTuples") == "1", "field data must have one tuple")
            field[array.get("Name")] = (array.get("type"), array.text.strip())
    if expect.get("time") is not None:
        require("TimeValue" in field, "no TimeValue field data")
        require(field["TimeValue"][0] == "Float64", "TimeValue must be Float64")
        require(float(field["TimeValue"][1]) == expect["time"], "TimeValue %s" % field["TimeValue"][1])
    if expect.get("step") is not None:
        require("Step" in field, "no Step field data")
        require(int(field["Step"][1]) == expect["step"], "Step %s" % field["Step"][1])

    # Every data array of the piece, with the number of tuples its parent implies.
    arrays = []
    for parent, tuples in (("CellData", n_cells), ("Points", n_points), ("Cells", None)):
        element = piece.find(parent)
        require(element is not None, "no %s element" % parent)
        for array in element.findall("DataArray"):
            require(array.get("format") == "appended", "%s is not appended" % array.get("Name"))
            require(array.get("type") in TYPES, "unknown type %s" % array.get("type"))
            arrays.append(
                {
                    "parent": parent,
                    "name": array.get("Name"),
                    "type": array.get("type"),
                    "components": int(array.get("NumberOfComponents", "1")),
                    "offset": int(array.get("offset")),
                    "tuples": tuples,
                }
            )
    names = [a["name"] for a in arrays]
    require(len(set(names)) == len(names), "array names are not unique: %s" % names)

    # Decode in file order: the arrays must tile the appended block without gaps.
    position = 0
    for array in sorted(arrays, key=lambda a: a["offset"]):
        require(array["offset"] == position, "%s starts at %d, the previous array ends at %d" % (array["name"], array["offset"], position))
        array["bytes"], position = decode(blob, data_start, array["offset"], compressed)
    require(position == data_end - data_start, "appended block has %d bytes, the arrays use %d" % (data_end - data_start, position))

    by_name = {a["name"]: a for a in arrays}

    def values(name, type_name=None):
        array = by_name[name]
        if type_name is not None:
            require(array["type"] == type_name, "%s is %s, expected %s" % (name, array["type"], type_name))
        code, size = TYPES[array["type"]]
        require(len(array["bytes"]) % size == 0, "%s has a partial element" % name)
        return struct.unpack("<%d%s" % (len(array["bytes"]) // size, code), array["bytes"])

    # Cell arrays: order, type, components, size and every bit of the values.
    cell_arrays = [a for a in arrays if a["parent"] == "CellData"]
    require([a["name"] for a in cell_arrays] == [e["name"] for e in expect["arrays"]], "cell arrays are %s" % [a["name"] for a in cell_arrays])
    for array, want in zip(cell_arrays, expect["arrays"]):
        name = array["name"]
        require(array["type"] == want["type"], "%s is %s, expected %s" % (name, array["type"], want["type"]))
        require(array["components"] == want["components"], "%s has %d components" % (name, array["components"]))
        size = n_cells * array["components"] * TYPES[array["type"]][1]
        require(len(array["bytes"]) == size, "%s has %d bytes, expected %d" % (name, len(array["bytes"]), size))
        if array["bytes"].hex() != want["hex"]:
            got = array["bytes"]
            ref = bytes.fromhex(want["hex"])
            first = next(i for i in range(min(len(got), len(ref))) if got[i] != ref[i])
            fail("%s differs from the expected values at byte %d" % (name, first))
    scalars = piece.find("CellData").get("Scalars")
    require(scalars is None or scalars in by_name, "active scalars %r is not an array" % scalars)
    vectors = piece.find("CellData").get("Vectors")
    require(vectors is None or by_name[vectors]["components"] == 3, "active vectors %r" % vectors)

    # Points.
    points_array = by_name["Points"]
    require(points_array["type"] == expect["point_type"], "points are %s, expected %s" % (points_array["type"], expect["point_type"]))
    require(points_array["components"] == 3, "points need three components")
    coords = values("Points")
    require(len(coords) == 3 * n_points, "points array has %d values, expected %d" % (len(coords), 3 * n_points))

    # Cells: types, offsets and connectivity.
    types = values("types", "UInt8")
    require(len(types) == n_cells, "types has %d entries" % len(types))
    require(all(t == VTK_VOXEL for t in types), "a cell is not a VTK_VOXEL")
    offsets = values("offsets", expect["index_type"])
    require(list(offsets) == [8 * (i + 1) for i in range(n_cells)], "offsets are not 8, 16, 24, ...")
    connectivity = values("connectivity", expect["index_type"])
    require(len(connectivity) == 8 * n_cells, "connectivity has %d entries" % len(connectivity))
    require(all(0 <= i < n_points for i in connectivity), "a point index is out of range")

    # Voxel geometry: point k of a voxel is the corner (k & 1, k >> 1 & 1, k >> 2 & 1).
    tolerance = 1e-6 if points_array["type"] == "Float32" else 1e-12
    used = set()
    for cell in range(n_cells):
        corner = connectivity[8 * cell : 8 * cell + 8]
        used.update(corner)
        p = [coords[3 * i : 3 * i + 3] for i in corner]
        dx = expect["sizes"][cell]
        centre = expect["centers"][cell]
        for k in range(8):
            for axis in range(3):
                want = centre[axis] + (((k >> axis) & 1) - 0.5) * dx
                if abs(p[k][axis] - want) > tolerance * max(1.0, abs(want)):
                    fail("cell %d corner %d axis %d is at %r, expected %r" % (cell, k, axis, p[k][axis], want))
    require(len(used) <= n_points, "more points used than written")

    print(
        json.dumps(
            {
                "ok": True,
                "cells": n_cells,
                "points": n_points,
                "points_used": len(used),
                "arrays": len(arrays),
                "compressed": compressed,
                "file_bytes": len(blob),
                "appended_bytes": data_end - data_start,
                "decoded_bytes": sum(len(a["bytes"]) for a in arrays),
            }
        )
    )


def check_vtp(path, expect_path):
    with open(path, "rb") as f:
        blob = f.read()
    with open(expect_path, "r", encoding="utf-8") as f:
        expect = json.load(f)

    at = blob.find(MARKER)
    require(at >= 0, "no <AppendedData encoding=\"raw\"> element")
    under = blob.find(b"_", at + len(MARKER))
    require(under >= 0, "no underscore before the appended data")
    require(blob[at + len(MARKER) : under].strip() == b"", "text between <AppendedData> and the underscore")
    data_start = under + 1
    require(blob.endswith(TAIL), "the file does not end with the closing tags")
    data_end = len(blob) - len(TAIL)

    root = ET.fromstring(blob[:at] + MARKER + b"</AppendedData></VTKFile>")
    require(root.tag == "VTKFile", "root element is %s" % root.tag)
    for key, value in (
        ("type", "PolyData"),
        ("version", "1.0"),
        ("byte_order", "LittleEndian"),
        ("header_type", "UInt64"),
    ):
        require(root.get(key) == value, "VTKFile %s is %r, expected %r" % (key, root.get(key), value))
    compressed = root.get("compressor") is not None
    if compressed:
        require(root.get("compressor") == "vtkZLibDataCompressor", "unknown compressor")
    require(compressed == expect["compressed"], "compression does not match the request")

    poly = root.find("PolyData")
    require(poly is not None, "no PolyData element")
    pieces = poly.findall("Piece")
    require(len(pieces) == 1, "expected one Piece, found %d" % len(pieces))
    piece = pieces[0]
    n_points = int(piece.get("NumberOfPoints"))
    n_polys = int(piece.get("NumberOfPolys"))
    for other in ("NumberOfVerts", "NumberOfLines", "NumberOfStrips"):
        require(piece.get(other) == "0", "%s is %r, expected 0" % (other, piece.get(other)))
    want_triangles = len(expect["triangles"])
    require(n_polys == want_triangles, "NumberOfPolys %d, expected %d" % (n_polys, want_triangles))
    require(n_points == 3 * want_triangles, "NumberOfPoints %d, expected %d" % (n_points, 3 * want_triangles))

    field = {}
    field_data = poly.find("FieldData")
    if field_data is not None:
        for array in field_data.findall("DataArray"):
            require(array.get("format") == "ascii", "field data must be ascii")
            require(array.get("NumberOfTuples") == "1", "field data must have one tuple")
            field[array.get("Name")] = (array.get("type"), array.text.strip())
    if expect.get("time") is not None:
        require("TimeValue" in field, "no TimeValue field data")
        require(field["TimeValue"][0] == "Float64", "TimeValue must be Float64")
        require(float(field["TimeValue"][1]) == expect["time"], "TimeValue %s" % field["TimeValue"][1])
    else:
        require("TimeValue" not in field, "a TimeValue nobody asked for")
    if expect.get("step") is not None:
        require("Step" in field, "no Step field data")
        require(int(field["Step"][1]) == expect["step"], "Step %s" % field["Step"][1])

    arrays = []
    for parent in ("CellData", "Points", "Polys"):
        element = piece.find(parent)
        require(element is not None, "no %s element" % parent)
        for array in element.findall("DataArray"):
            require(array.get("format") == "appended", "%s is not appended" % array.get("Name"))
            require(array.get("type") in TYPES, "unknown type %s" % array.get("type"))
            arrays.append(
                {
                    "parent": parent,
                    "name": array.get("Name"),
                    "type": array.get("type"),
                    "components": int(array.get("NumberOfComponents", "1")),
                    "offset": int(array.get("offset")),
                }
            )
    names = [a["name"] for a in arrays]
    require(len(set(names)) == len(names), "array names are not unique: %s" % names)

    # Decode in file order: the arrays must tile the appended block without gaps.
    position = 0
    for array in sorted(arrays, key=lambda a: a["offset"]):
        require(array["offset"] == position, "%s starts at %d, the previous array ends at %d" % (array["name"], array["offset"], position))
        array["bytes"], position = decode(blob, data_start, array["offset"], compressed)
    require(position == data_end - data_start, "appended block has %d bytes, the arrays use %d" % (data_end - data_start, position))
    by_name = {a["name"]: a for a in arrays}

    def values(name, type_name=None):
        array = by_name[name]
        if type_name is not None:
            require(array["type"] == type_name, "%s is %s, expected %s" % (name, array["type"], type_name))
        code, size = TYPES[array["type"]]
        require(len(array["bytes"]) % size == 0, "%s has a partial element" % name)
        return struct.unpack("<%d%s" % (len(array["bytes"]) // size, code), array["bytes"])

    # Cell arrays: one tuple per triangle; order, type, components, size, every bit.
    cell_arrays = [a for a in arrays if a["parent"] == "CellData"]
    require([a["name"] for a in cell_arrays] == [e["name"] for e in expect["arrays"]], "cell arrays are %s" % [a["name"] for a in cell_arrays])
    for array, want in zip(cell_arrays, expect["arrays"]):
        name = array["name"]
        require(array["type"] == want["type"], "%s is %s, expected %s" % (name, array["type"], want["type"]))
        require(array["components"] == want["components"], "%s has %d components" % (name, array["components"]))
        size = n_polys * array["components"] * TYPES[array["type"]][1]
        require(len(array["bytes"]) == size, "%s has %d bytes, expected %d" % (name, len(array["bytes"]), size))
        if array["bytes"].hex() != want["hex"]:
            got = array["bytes"]
            ref = bytes.fromhex(want["hex"])
            first = next(i for i in range(min(len(got), len(ref))) if got[i] != ref[i])
            fail("%s differs from the expected values at byte %d" % (name, first))
    scalars = piece.find("CellData").get("Scalars")
    require(scalars is None or (scalars in by_name and by_name[scalars]["components"] == 1), "active scalars %r" % scalars)
    vectors = piece.find("CellData").get("Vectors")
    require(vectors is None or by_name[vectors]["components"] == 3, "active vectors %r" % vectors)

    # Points and polygons: every polygon is a triangle with three points of its own.
    points_array = by_name["Points"]
    require(points_array["type"] == expect["point_type"], "points are %s, expected %s" % (points_array["type"], expect["point_type"]))
    require(points_array["components"] == 3, "points need three components")
    coords = values("Points")
    require(len(coords) == 3 * n_points, "points array has %d values, expected %d" % (len(coords), 3 * n_points))
    offsets = values("offsets", expect["index_type"])
    require(list(offsets) == [3 * (i + 1) for i in range(n_polys)], "offsets are not 3, 6, 9, ...")
    connectivity = values("connectivity", expect["index_type"])
    require(len(connectivity) == 3 * n_polys, "connectivity has %d entries" % len(connectivity))
    require(sorted(connectivity) == list(range(n_points)), "the polygons do not use every point exactly once")
    tolerance = 1e-6 if points_array["type"] == "Float32" else 0.0
    for t, triangle in enumerate(expect["triangles"]):
        for k in range(3):
            i = connectivity[3 * t + k]
            for axis in range(3):
                got = coords[3 * i + axis]
                want = triangle[k][axis]
                if abs(got - want) > tolerance * max(1.0, abs(want)):
                    fail("triangle %d corner %d axis %d is at %r, expected %r" % (t, k, axis, got, want))

    print(
        json.dumps(
            {
                "ok": True,
                "triangles": n_polys,
                "points": n_points,
                "arrays": len(arrays),
                "compressed": compressed,
                "file_bytes": len(blob),
                "appended_bytes": data_end - data_start,
                "decoded_bytes": sum(len(a["bytes"]) for a in arrays),
            }
        )
    )


def check_pvd(path):
    root = ET.parse(path).getroot()
    require(root.tag == "VTKFile" and root.get("type") == "Collection", "not a Collection file")
    require(root.get("byte_order") == "LittleEndian", "byte_order")
    collection = root.find("Collection")
    require(collection is not None, "no Collection element")
    entries = []
    base = os.path.dirname(os.path.abspath(path))
    for dataset in collection.findall("DataSet"):
        time = float(dataset.get("timestep"))
        file = dataset.get("file")
        entries.append({"time": time, "file": file, "exists": os.path.isfile(os.path.join(base, file))})
    times = [e["time"] for e in entries]
    require(times == sorted(times), "time steps are not in order: %s" % times)
    require(len(set(times)) == len(times), "a time step is listed twice")
    print(json.dumps({"ok": True, "entries": entries}))


def main():
    if len(sys.argv) == 4 and sys.argv[1] == "vtu":
        check_vtu(sys.argv[2], sys.argv[3])
    elif len(sys.argv) == 4 and sys.argv[1] == "vtp":
        check_vtp(sys.argv[2], sys.argv[3])
    elif len(sys.argv) == 3 and sys.argv[1] == "pvd":
        check_pvd(sys.argv[2])
    else:
        print(__doc__)
        sys.exit(2)


if __name__ == "__main__":
    main()
