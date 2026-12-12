"""Order symmetric similarity scores for the map-by-map reading, independently of any figure.

Each value belongs to one unordered pair. Omitted and unreadable scores stay missing in the
printed matrix and the means. They take the largest observed distance only for clustering.
"""

METHOD = 'average linkage on 1 - value'
RANKING = 'least like the others (mean with them)'


def clustered(names, value):
    """Map labels in the same leaf order used by the default heatmap."""
    return clustering(names, value)[0]


def clustering(names, value, method='average'):
    """Return leaf labels and SciPy linkage rows, without SciPy on the result page.

    Each join puts the lower cluster id first. On ties use the original map slots in order.
    A missing pair counts as the farthest observed pair for the tree only.
    """
    if method not in ('average', 'complete', 'single'):
        raise ValueError(f'unknown linkage method {method!r}')
    joins = []
    known = [v for i, a in enumerate(names) for b in names[i + 1:] if (v := value(a, b)) is not None]
    far = 1 - min(known, default=0)
    members = {i: [n] for i, n in enumerate(names)}
    ids = {i: i for i in members}          # scipy's cluster id of each slot
    formed = len(names)
    dist = {}
    for i, a in enumerate(names):
        for j in range(i + 1, len(names)):
            v = value(a, names[j])
            dist[i, j] = far if v is None else 1 - v
    while len(members) > 1:
        (i, j) = min(dist, key=lambda ij: (dist[ij], ij))
        ni, nj = len(members[i]), len(members[j])
        for k in members:
            if k not in (i, j):
                a, b = dist[min(i, k), max(i, k)], dist[min(j, k), max(j, k)]
                if method == 'average':
                    d = (ni * a + nj * b) / (ni + nj)
                else:
                    d = max(a, b) if method == 'complete' else min(a, b)
                dist[min(i, k), max(i, k)] = d
        first, second = (i, j) if ids[i] < ids[j] else (j, i)
        joins.append((ids[first], ids[second], max(0, dist[i, j]), ni + nj))
        members[i] = members[first] + members[second]
        members.pop(j)
        ids[i], formed = formed, formed + 1
        dist = {ij: v for ij, v in dist.items() if j not in ij}
    return next(iter(members.values())), joins


def least_like(order, value):
    """Maps by ascending mean similarity to the other maps, keeping leaf order for ties."""
    means = {}
    for a in order:
        got = [v for b in order if b != a and (v := value(a, b)) is not None]
        if got:
            means[a] = sum(got) / len(got)
    return sorted(means.items(), key=lambda item: item[1])
