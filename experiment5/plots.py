"""Rebuild the two report figures from the published predictions and their checked summaries."""

import argparse
import json
import os
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Rectangle
import numpy as np

ROOT = Path(__file__).resolve().parent
INK, GREEN, RED = '#143755', '#09695e', '#b54c23'
PALE = '#d5dfe4'


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def resolve_fonts(folder):
    if folder is None:
        paths = [Path.home() / 'AppData' / 'Local', Path.home() / '.cache']
        if os.environ.get('LOCALAPPDATA'):
            paths.insert(0, Path(os.environ['LOCALAPPDATA']))
        candidate = next((p for path in paths for p in (path / 'TectonicProject').rglob(
            'FandolSong-Regular.otf') if (p.parent / 'texgyretermes-regular.otf').is_file()), None)
        if candidate:
            folder = candidate.parent
    if not folder or not all((folder / name).is_file() for name in (
            'FandolSong-Regular.otf', 'texgyretermes-regular.otf')):
        raise ValueError('Point --fonts at FandolSong-Regular.otf and texgyretermes-regular.otf')
    return (
        FontProperties(fname=folder / 'FandolSong-Regular.otf', size=12),
        FontProperties(fname=folder / 'texgyretermes-regular.otf', size=12),
    )


def confusion(runs, dest, cn, en):
    fig = plt.figure(figsize=(5.95, 2.76), facecolor='white')
    ramp = LinearSegmentedColormap.from_list(
        'probabilities', ['#f3f7f9', '#acd2da', '#377a96', '#113957']
    )
    labels = ['负面', '中性', '正面']
    for i, (name, title) in enumerate([('fusion', '原融合方案'), ('product', '乘积核')]):
        cm = np.mean([r['metrics'][name]['cm'] for r in runs], axis=0)
        p = 100 * cm / cm.sum(axis=1, keepdims=True)
        left = 0.105 + i * 0.486
        ax = fig.add_axes([left, 0.18, 0.383, 0.657])
        ax.imshow(p, cmap=ramp, aspect='auto', vmin=0, vmax=100)
        ax.set_xticks(range(3), labels, fontproperties=cn)
        ax.set_yticks(range(3), labels, fontproperties=cn)
        ax.tick_params(length=0, pad=5)
        ax.spines[:].set_visible(False)
        for k in (0.5, 1.5):
            ax.axvline(k, color='white', linewidth=1.5)
            ax.axhline(k, color='white', linewidth=1.5)
        for y, x in np.ndindex(p.shape):
            ax.text(
                x,
                y,
                f'{p[y, x]:.1f}%',
                ha='center',
                va='center',
                fontproperties=en,
                color='white' if p[y, x] > 58 else '#0e3048',
            )
        fig.text(left + 0.19, 0.942, title, ha='center', va='center', fontproperties=cn, color=INK)
    fig.savefig(dest, dpi=360, facecolor='white')
    plt.close(fig)


def ambiguity(runs, dest, cn, en):
    fig = plt.figure(figsize=(5.95, 2.86), facecolor='white')
    ax = fig.add_axes([0.087, 0.167, 0.89, 0.652])
    groups = [r['ambiguity']['text'] for r in runs]

    def rate(key):
        return np.mean([[100 * c[key] / c['total'] for c in row] for row in groups], axis=0)

    gains, losses = rate('corrected'), rate('lost')
    limit = float(np.ceil((max(gains.max(), losses.max()) + 3) / 5) * 5)
    x = np.arange(4)
    ax.set_ylim(0, limit)
    ax.set_xlim(-0.52, 3.52)
    ticks = np.arange(0, limit + 0.01, 5 if limit <= 25 else 10)
    ax.set_yticks(ticks, [str(int(t)) + '%' for t in ticks], fontproperties=en)
    ax.set_xticks(x, ['最低', '较低', '较高', '最高'], fontproperties=cn)
    ax.spines[['top', 'right', 'left']].set_visible(False)
    ax.spines['bottom'].set_color('#8c9ca7')
    ax.tick_params(length=0, pad=5)
    ax.set_axisbelow(True)
    ax.grid(axis='y', color=PALE, linewidth=0.55)
    for offset, values, color in [(-0.18, gains, GREEN), (0.18, losses, RED)]:
        ax.bar(x + offset, values, width=0.31, color=color)
        for j, v in enumerate(values):
            ax.text(
                j + offset,
                v + limit * 0.015,
                f'{v:.1f}',
                ha='center',
                va='bottom',
                fontproperties=en,
                color=color,
            )
    for left, label, color in [(0.585, '纠正', GREEN), (0.795, '引错', RED)]:
        fig.add_artist(
            Rectangle((left, 0.903), 0.023, 0.048, facecolor=color, transform=fig.transFigure)
        )
        fig.text(left + 0.035, 0.926, label, ha='left', va='center', fontproperties=cn, color=INK)
    fig.text(0.014, 0.926, '组内样本占比', fontproperties=cn, color=INK, va='center')
    fig.savefig(dest, dpi=360, facecolor='white')
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, default=ROOT / 'results')
    parser.add_argument('--out', type=Path, default=ROOT / 'reproduced_figures')
    parser.add_argument('--fonts', type=Path, help='Folder with the two original report fonts')
    args = parser.parse_args()
    inputs = args.results / 'confirmation'
    repeats = [
        read(inputs / f'seed{seed}' / 'kernel.json') for seed in read(inputs / 'decision.json')['seeds']
    ]
    args.out.mkdir(parents=True, exist_ok=True)
    fonts = resolve_fonts(args.fonts)
    confusion(repeats, args.out / 'confusion.png', *fonts)
    ambiguity(repeats, args.out / 'ambiguity.png', *fonts)
