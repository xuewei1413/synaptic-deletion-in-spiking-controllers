"""Registered HH edits, without changing source types or interface connections."""

from snn_mechanism_study.experiments.e1_m1.common import np, digest


def array_hash(array):
    return digest(np.ascontiguousarray(array).tobytes())


def hh_edges(adjacency):
    a = np.asarray(adjacency)
    if a.shape != (128, 128) or not np.isin(a, [0, 1]).all():
        raise ValueError("Expected a binary 128-neuron adjacency")
    allowed = np.zeros_like(a, dtype=bool)
    allowed[8:126, :8] = True
    allowed[8:126, 8:126] = True
    allowed[126:, 8:126] = True
    np.fill_diagonal(allowed, False)
    if np.any(a[~allowed]):
        raise ValueError("Illegal source topology")
    return np.argwhere(a[8:126, 8:126] != 0).astype(np.int64) + 8


def sample_edges(adjacency, count, seed):
    edges = hh_edges(adjacency)
    if not isinstance(count, (int, np.integer)) or not 0 <= count <= len(edges):
        raise ValueError("Invalid deletion count")
    if count == 0:
        return np.empty((0, 2), dtype=np.int64)
    if seed is None:
        raise ValueError("A registered random seed is required")
    selected = np.sort(np.random.RandomState(seed).choice(len(edges), count, replace=False))
    return edges[selected]


def apply(adjacency, weights, neuron_types, selected):
    a, w, types = np.asarray(adjacency), np.asarray(weights), np.asarray(neuron_types)
    edges = hh_edges(a)
    if w.shape != a.shape or types.shape != (128,) or not np.isfinite(w).all():
        raise ValueError("Invalid weights or types")
    signs = np.where(types == -1, -1.0, 1.0)
    expected = a * (0.6 * signs)[None, :]
    if not np.array_equal(w, expected):
        raise ValueError("Weights do not match the native signed adjacency")
    selected = np.asarray(selected)
    if selected.shape != (len(selected), 2) or selected.dtype.kind not in "iu":
        raise ValueError("Expected integer target/source pairs")
    valid = {tuple(pair) for pair in edges.tolist()}
    pairs = [tuple(pair) for pair in selected.tolist()]
    if len(set(pairs)) != len(pairs) or any(pair not in valid for pair in pairs):
        raise ValueError("Deletion is duplicate, absent or outside HH")
    if pairs != sorted(pairs):
        raise ValueError("Deletion pairs are not in registered edge order")
    after_a, after_w = a.copy(), w.copy()
    if pairs:
        target, source = selected.T
        after_a[target, source] = 0
        after_w[target, source] = 0
    changed = np.argwhere(a != after_a)
    np.testing.assert_array_equal(changed, selected)
    mask = np.ones(a.shape, dtype=bool)
    if pairs:
        mask[selected[:, 0], selected[:, 1]] = False
    np.testing.assert_array_equal(after_w[mask], w[mask])
    return after_a, after_w, {
        "passed": True, "deletion_count": len(pairs), "hh_denominator": len(edges),
        "actual_fraction": len(pairs) / len(edges) if len(edges) else 0.0,
        "excitatory_sources_removed": int(sum(types[source] == 1 for _, source in pairs)),
        "inhibitory_sources_removed": int(sum(types[source] == -1 for _, source in pairs)),
        "original_adjacency_sha256": array_hash(a.astype(np.uint8)),
        "edited_adjacency_sha256": array_hash(after_a.astype(np.uint8)),
        "original_weights_sha256": array_hash(w), "edited_weights_sha256": array_hash(after_w),
        "selected_pairs_sha256": array_hash(selected.astype(np.int64)),
        "unselected_entries_unchanged": True, "interfaces_unchanged": True,
    }
