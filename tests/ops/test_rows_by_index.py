"""`x[ids]` along the first axis of a `float32` CPU table (`rows_at` in aten.rs, issue #623).

From 16384 values on, the rows are copied on all threads. Upstream's rule is stated here in
Python: row `ids[i]` of the result, a negative place counts from the end, the shape is that of
`ids` followed by the row's, and a place outside is refused by name.
"""

import _C
import _skip

INDEX = "aten.index.Tensor"


def _table(rows, *row, start=0):
    count = rows
    for n in row:
        count *= n
    return _C._tensor_from_flat([float(start + i) for i in range(count)], [rows, *row], dtype=_C.float32)


def _ids(count, rows):
    """All over the table, some twice, some from the end."""
    return [(i * 7919 + i // 3) % rows - (rows if i % 5 == 0 else 0) for i in range(count)]


def test_the_rows_are_those_named():
    for rows, width in ((300, 64), (2000, 16), (40000, 1), (3, 8192)):
        for count in (1, 5, 260, 1025, 20000 // width + 1):
            ids = _ids(count, rows)
            got = _C._aten_dispatch(INDEX, _table(rows, width), [_C._tensor_from_flat(ids, [count], dtype=_C.int64)])
            assert list(got.shape) == [count, width]
            assert got.tolist() == [[float((i % rows) * width + k) for k in range(width)] for i in ids], (rows, width, count)


def test_the_shape_of_the_places_comes_first():
    ids = _ids(24, 50)
    for shape in ([24], [2, 12], [2, 3, 4], [1, 24, 1]):
        got = _C._aten_dispatch(INDEX, _table(50, 40, 32), [_C._tensor_from_flat(ids, shape, dtype=_C.int64)])
        assert list(got.shape) == [*shape, 40, 32]
        assert list(got.stride()) == [int(24 * 1280 / _product(shape[:i + 1])) for i in range(len(shape))] + [32, 1]
        flat = _C._aten_dispatch("aten.view.default", got, [24, 1280]).tolist()
        assert flat == [[float((i % 50) * 1280 + k) for k in range(1280)] for i in ids]
    one = _C._aten_dispatch(INDEX, _table(20000), [_C._tensor_from_flat(_ids(17000, 20000), [17000], dtype=_C.int64)])
    assert one.tolist() == [float(i % 20000) for i in _ids(17000, 20000)]


def _product(values):
    out = 1
    for v in values:
        out *= v
    return out


def test_a_part_of_a_table_and_int32_places():
    whole = _table(400, 64)
    part = _C._aten_dispatch("aten.slice.Tensor", whole, 0, 100, 400)
    ids = _ids(300, 300)
    got = _C._aten_dispatch(INDEX, part, [_C._tensor_from_flat(ids, [300], dtype=_C.int32)])
    assert got.tolist() == [[float((100 + i % 300) * 64 + k) for k in range(64)] for i in ids]
    # Columns lie apart in memory: the other way, the same answer.
    turned = _C._aten_dispatch("aten.t.default", _table(64, 300))
    got = _C._aten_dispatch(INDEX, turned, [_C._tensor_from_flat(ids, [300], dtype=_C.int64)])
    assert got.tolist() == [[float(k * 300 + i % 300) for k in range(64)] for i in ids]


def test_a_place_outside_is_refused():
    for bad in (300, -301):
        try:
            _C._aten_dispatch(INDEX, _table(300, 128), [_C._tensor_from_flat([0] * 200 + [bad], [201], dtype=_C.int64)])
        except IndexError as error:
            assert f"index {bad} is out of bounds for dimension 0 with size 300" in str(error), error
        else:
            raise AssertionError(bad)


def test_the_result_is_its_own_memory():
    table = _table(300, 64)
    got = _C._aten_dispatch(INDEX, table, [_C._tensor_from_flat(list(range(300)), [300], dtype=_C.int64)])
    _C._aten_dispatch("aten.mul_.Scalar", got, 0.0)
    assert table.tolist()[1][:2] == [64.0, 65.0]


def _main():
    items = [(name, fn) for name, fn in sorted(globals().items()) if name.startswith("test_")]
    return _skip.run_tests(items, "ops/test_rows_by_index")


if __name__ == "__main__":
    raise SystemExit(1 if _main() else 0)
