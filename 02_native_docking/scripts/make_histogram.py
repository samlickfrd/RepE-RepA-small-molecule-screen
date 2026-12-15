"""Render finite, successful docking affinities; safe on headless compute nodes."""
import argparse
import csv
import math
from pathlib import Path
import statistics

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def make_histogram(results_csv, histogram_out, title='Docking Score Distribution'):
    affinities = []
    with open(results_csv) as handle:
        for row in csv.DictReader(handle):
            if row.get('status') != 'docked':
                continue
            try:
                score = float(row['affinity'])
            except (KeyError, TypeError, ValueError):
                continue
            if math.isfinite(score):
                affinities.append(score)
    mean = statistics.mean(affinities) if affinities else None
    sd = statistics.stdev(affinities) if len(affinities) > 1 else 0
    figure, axes = plt.subplots(figsize=(8, 5))
    if affinities:
        axes.hist(affinities, bins=15, color='steelblue', edgecolor='black')
        axes.axvline(mean, color='black', label=f'Mean ({mean:.2f})')
        axes.legend()
    else:
        axes.text(.5, .5, 'No successful docking scores', transform=axes.transAxes, ha='center')
    axes.set(xlabel='Docking affinity (kcal/mol)', ylabel='Number of compounds',
             title=f'{title}\nSuccessful scores: {len(affinities):,}')
    axes.invert_xaxis()
    figure.tight_layout()
    Path(histogram_out).parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(histogram_out, dpi=150)
    plt.close(figure)
    print(f'Docked: {len(affinities)}, Mean: {mean}, SD: {sd:.3f}')
    return {'docked': len(affinities), 'mean': mean, 'sd': sd}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results_csv')
    parser.add_argument('histogram_out')
    parser.add_argument('--title', default='Docking Score Distribution')
    args = parser.parse_args()
    make_histogram(args.results_csv, args.histogram_out, args.title)
