"""Conservative grouping for the confirmation splits, using only the labelled training inputs."""

from __future__ import annotations

from collections import Counter
import zipfile

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

from dataset import image

SIZE = 16
MAX_RMSE = 2


def extra_edges(thumbs, sizes, groups):
    """Prefilter on block means, then test the exact integer distance on RGB thumbnails."""
    count = len(groups)
    if thumbs.shape != (count, SIZE, SIZE, 3):
        raise ValueError('Expected one 16 by 16 RGB thumbnail per training row')
    small = thumbs.reshape(count, 4, 4, 4, 4, 3).mean(axis=(2, 4)).reshape(count, -1)
    # Block averaging cannot increase mean squared distance. The filter cannot drop a valid pair.
    radius = MAX_RMSE * np.sqrt(small.shape[1]) + 1e-9
    candidates = cKDTree(small).query_pairs(radius)
    edges = []
    for i, j in sorted(candidates):
        if groups[i] == groups[j]:
            continue
        w, h = sizes[i]
        v, u = sizes[j]
        if 40 * abs(w * u - v * h) > min(w * u, v * h):
            continue
        diff = thumbs[i].astype(np.int32) - thumbs[j]
        squared = int((diff * diff).sum())
        if squared <= MAX_RMSE**2 * diff.size:
            edges.append([int(i), int(j), squared])
    return edges


def join(groups, edges):
    parent = np.asarray(groups, dtype=int).copy()

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, j, _ in edges:
        a, b = root(i), root(j)
        parent[max(a, b)] = min(a, b)
    return np.array([root(i) for i in range(len(parent))])


def inspect(data):
    n = len(data['y'])
    thumbs, sizes = [], []
    with zipfile.ZipFile(data['path']) as archive:
        for key in data['ids'][:n]:
            im = image(archive.read(data['prefix'] + 'data/' + key + '.jpg'))
            sizes.append(im.size)
            thumbs.append(np.asarray(im.resize((SIZE, SIZE), Image.Resampling.LANCZOS)))
    edges = extra_edges(np.stack(thumbs), sizes, data['groups'])
    groups = join(data['groups'], edges)
    ratio = np.asarray([min(w, h) / max(w, h) for w, h in sizes])
    stats = {
        'size': SIZE,
        'max_rmse': MAX_RMSE,
        'max_aspect_ratio_factor': 1.025,
        'edges': edges,
        'components': len(set(groups)),
        'largest_group': max(Counter(groups).values()),
        'mean_center_retained': float(ratio.mean()),
        'below_two_thirds': int(sum(ratio < 2 / 3)),
    }
    return groups, stats, ratio


def verify_partition(path, data, splits):
    """Reject frozen inner selections if even one identity or assigned fold changed."""
    import csv

    names = [num for num, _, _, _ in splits]
    n = len(data['y'])
    outer = np.full(n, -1)
    for name, _, holdout, _ in splits:
        if name != 'full':
            outer[holdout] = int(name)
    if (outer < 0).any():
        raise ValueError('Missing outer fold')
    with path.open(encoding='utf8', newline='') as fp:
        reader = csv.reader(fp)
        expected = ['guid', 'group', 'outer', *[f'inner_{k}' for k in names]]
        if next(reader, None) != expected:
            raise ValueError('Frozen partition columns differ')
        for i in range(n):
            fields = [
                data['ids'][i],
                data['groups'][i],
                outer[i],
                *[inner[i] for _, _, _, inner in splits],
            ]
            if next(reader, None) != list(map(str, fields)):
                raise ValueError(f'Frozen GUID, content group or fold changed at row {i}')
        if next(reader, None) is not None:
            raise ValueError('Unexpected frozen split rows')
