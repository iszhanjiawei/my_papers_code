"""Generate the complete five-system table from one fixed JointDub checkpoint."""
import argparse
import csv
from pathlib import Path

FORMATS = ('Podcast', 'Interview', 'News', 'Education', 'Entertainment', 'Discussion', 'Speech', 'Vlog', 'All')
METRICS = ('SPKSIM', 'WER', 'EMOSIM', 'AVSync')
OUT = Path(__file__).resolve().parents[2] / 'build' / 'format-results'


def render(source, variant):
    with source.open() as f:
        data = {(r['format'],r['key']):r for r in csv.DictReader(f)}
    keys = (variant,'align','pro','style','speaker2')
    lines = [r'\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}ll*{9}{r}@{}}', r'\toprule',
             'Metric & Method & ' + ' & '.join(FORMATS) + r' \\']
    for metric in METRICS:
        lines.append(r'\midrule')
        best = min if metric == 'WER' else max
        direction = r'$\downarrow$' if metric == 'WER' else r'$\uparrow$'
        for i,key in enumerate(keys):
            cells = [metric + r'\,' + direction if i==0 else '', data['All',key]['model']]
            for fmt in FORMATS:
                scores = {k:float(data[fmt,k][metric]) for k in keys}
                txt = f'{scores[key]:.2f}'
                cells.append(r'\textbf{' + txt + '}' if scores[key]==best(scores.values()) else txt)
            lines.append(' & '.join(cells) + r' \\')
    lines.extend([r'\bottomrule', r'\end{tabular*}'])
    return '\n'.join(lines)+'\n'


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=OUT)
    args=parser.parse_args()
    for key in ('joint500','joint1000'):
        d=args.out/key
        d.mkdir(exist_ok=True,parents=True)
        (d/'format_scores.tex').write_text(render(args.out/'scores.csv',key))
