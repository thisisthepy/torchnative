"""What the vendored exir needs from torchnative in place of its third-party imports.

Written by scripts/vendor/vendor_exir.py (issue #423, R5-V). Each name stands in
for one import of a package torchnative does not depend on, or for a step
torchnative does not run; the PATCHES list of the script says which import.
"""

import torch


def tabulate(rows, headers=(), tablefmt=None, **_kwargs):
    """`tabulate.tabulate`'s plain layout, for exir's delegation report text.

    Columns are left-aligned and separated by two spaces, with a dashed rule
    under the headers. The text is not byte-equal to tabulate's own formats;
    it only feeds a human-readable report."""
    table = [[str(c) for c in headers]] if headers else []
    table += [[str(c) for c in row] for row in rows]
    if not table:
        return ""
    width = [max(len(r[i]) if i < len(r) else 0 for r in table) for i in range(max(len(r) for r in table))]
    lines = ["  ".join(c.ljust(width[i]) for i, c in enumerate(r)).rstrip() for r in table]
    if headers:
        lines.insert(1, "  ".join("-" * w for w in width))
    return "\n".join(lines)


def _is_conv_node(n):
    """torchao 0.18.0 `torchao/quantization/pt2e/utils.py::_is_conv_node`, copied."""
    return n.op == "call_function" and n.target in [
        torch.ops.aten.conv1d.default,
        torch.ops.aten.conv1d.padding,
        torch.ops.aten.conv2d.default,
        torch.ops.aten.conv2d.padding,
        torch.ops.aten.conv3d.default,
        torch.ops.aten.conv3d.padding,
    ]


def _is_conv_transpose_node(n):
    """torchao 0.18.0 `torchao/quantization/pt2e/utils.py::_is_conv_transpose_node`, copied."""
    return n.op == "call_function" and n.target in [
        torch.ops.aten.conv_transpose1d,
        torch.ops.aten.conv_transpose1d.default,
        torch.ops.aten.conv_transpose2d,
        torch.ops.aten.conv_transpose2d.input,
    ]


class numpy_isclose_only:  # noqa: N801 - stands in for the module name `np`
    """`numpy.isclose` for two real scalars, numpy's formula and defaults:
    `abs(a - b) <= atol + rtol * abs(b)`, NaN never close (equal_nan=False),
    equal infinities close."""

    @staticmethod
    def isclose(a, b, rtol=1e-05, atol=1e-08, equal_nan=False):
        a, b = float(a), float(b)
        if a != a or b != b:
            return equal_nan and a != a and b != b
        if a in (float("inf"), float("-inf")) or b in (float("inf"), float("-inf")):
            return a == b
        return abs(a - b) <= atol + rtol * abs(b)


def flatc_refused(*_args, **_kwargs):
    raise NotImplementedError(
        "flatc: torchnative never starts flatc; the XNNPACK payload is serialised by "
        "torch._C._et_serialize_xnnpack (issue #423, R5-S1)")


def serialize_xnnpack_binary(xnnpack_graph, constant_data_bytes):
    """exir's `serialize_xnnpack_binary`, computed by torchnative's Rust serializer."""
    from torchnative.export import et_serialize

    return et_serialize.serialize_xnnpack_binary(xnnpack_graph, constant_data_bytes)


def etrecord_refused():
    raise NotImplementedError(
        "ETRecord: executorch.devtools is not part of torchnative's vendored exir (issue #423, R5-V)")


def legalize_graph_in_place(gm):
    """`torch.fx.passes.tools_common.legalize_graph`'s order, without its copy (issue #443).

    Upstream's function builds a new graph with a copy of every node and gives
    it to the module, which recompiles. exir calls it once per partition, on
    the whole graph: 215 times over about 5000 nodes for SmolLM2-135M. This
    computes the same order with the same queue and moves the nodes to it. Each
    node's users are then put in that order too, as the copy's would be, since
    the next call's order depends on it. The program emitted is byte for byte
    the same."""
    import collections
    import operator

    prioritized = [
        operator.add, operator.mul, operator.sub, operator.floordiv, operator.truediv, operator.mod,
        operator.le, operator.lt, operator.ge, operator.gt, operator.eq, operator.ne,
        torch.ops.aten.sym_constrain_range.default,
        torch.ops.aten.sym_constrain_range_for_size.default,
        torch.ops.aten._assert_async.msg,
        torch.ops.aten.scalar_tensor.default,
        torch.ops.aten._assert_scalar.default,
    ]
    graph = gm.graph
    nodes = list(graph.nodes)
    indeg = dict.fromkeys(nodes, 0)
    for node in nodes:
        for user in node.users:
            indeg[user] += 1
    queue = collections.deque(node for node in nodes if indeg[node] == 0)
    order = []
    while queue:
        cur = queue.popleft()
        order.append(cur)
        for user in cur.users:
            indeg[user] -= 1
            if indeg[user] == 0:
                if user.op == "call_function" and user.target in prioritized:
                    queue.appendleft(user)
                else:
                    queue.append(user)
    if len(order) < len(nodes):
        raise RuntimeError(
            f"Input graph has cycles, unable to add {[node for node in indeg if indeg[node] != 0]}")
    position = {}
    root = graph._root
    for index, node in enumerate(order):
        root.prepend(node)
        position[node] = index
    for node in order:
        if len(node.users) > 1:
            users = sorted(node.users, key=position.__getitem__)
            node.users.clear()
            node.users.update(dict.fromkeys(users))
    return gm
