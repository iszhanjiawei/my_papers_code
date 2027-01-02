"""Validate frozen CrossDub-Bench runs and group the archived clip scores by format."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import numpy as np

HERE = Path(__file__).resolve().parent
PAPER = HERE.parents[1]
DEFAULT_ROOT = PAPER.parents[2] / 'crossdub_eval'
DEFAULT_OUT = PAPER / 'build' / 'format-results'
RUNS = {
    'joint500': ('JointDub', '150500 EMA', 'mmdit_rl_cross_dual_v4_equal_speakervid_g16_150500', 'model_150500.pt'),
    'joint1000': ('JointDub', '151000 EMA', 'mmdit_rl_cross_dual_v4_equal_speakervid_g16_151000', 'model_151000.pt'),
    'align': ('AlignDiT', '100k EMA', 'baseline_100k', 'model_100000.pt'),
    'pro': ('ProDubber', 'Stage 2 50k', 'produbber_50k', 'step_2nd_050000.pth'),
    'style': ('StyleDubber', '50k', 'styledubber_voxdub_50k', '50000.pth.tar'),
    'speaker2': ('Speaker2Dubber', '100k', 'speaker2dubber_100k', '100000.pth.tar'),
}
BASELINES = ('align', 'pro', 'style', 'speaker2')
FIELDS = dict(SPKSIM='sim', WER='wer', EMOSIM='emosim', AVSync='avsync')
# The paired formats share a question, a metric and the same two comparators.
PANELS = {'Podcast': 'SPKSIM', 'News': 'WER', 'Entertainment': 'EMOSIM', 'Speech': 'AVSync',
          'Interview': 'SPKSIM', 'Education': 'WER', 'Discussion': 'EMOSIM', 'Vlog': 'AVSync'}
EXPECTED = dict(Podcast=324, Interview=166, Entertainment=121, Speech=117,
                News=86, Education=85, Discussion=53, Vlog=48)
REPS = 10000
SEED = 20270103
LABEL_SHA = '42dac575f61d1a4dacb47572da2d618ee57cd880941d79b8aeab6da5c21b4534'


def sha(p):
    digest = hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda: f.read(8388608), b''):
            digest.update(chunk)
    return digest.hexdigest()


def load(p):
    return json.loads(p.read_text())


def read_lines(p):
    rows = []
    for line in p.read_text().splitlines():
        if line.lstrip().startswith('{'):
            rows.append(json.loads(line))
        elif line.strip() and line.partition(':')[0] not in ('SIM', 'WER', 'EMOSIM', 'AVSYNC'):
            raise ValueError(f'Unexpected line in {p}: {line[:50]}')
    return rows


def write(p, rows):
    with p.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def distance(ref, hyp):
    """Minimum word edits using exactly the normalized tokens stored with each run."""
    if ref == hyp:
        return 0
    row = list(range(len(hyp) + 1))
    for i, word in enumerate(ref, 1):
        new = [i]
        for j, token in enumerate(hyp, 1):
            new.append(min(row[j]+1, new[-1]+1, row[j-1]+(word != token)))
        row = new
    return row[-1]


def get_manifest(root, folder):
    cfg = load(root / 'paper_benchmark.json')
    release = Path(cfg['release'])
    pairs = Path(cfg['source_pairs'])
    assert sha(pairs) == cfg['source_pairs_sha256']
    for kind in ('inference', 'evaluation'):
        f = f'setting2/{kind}.jsonl'
        assert sha(release / f) == cfg['sha256'][f]
    evaluation = read_lines(release / 'setting2/evaluation.jsonl')
    scenes = folder / 'scene_audit'
    assert sha(scenes / 'formats.json') == LABEL_SHA
    labels = load(scenes / 'formats.json')
    with (scenes / 'figure_source.csv').open() as f:
        figure = list(csv.DictReader(f))
    info = {}
    for i, (ev, pair, label, fig) in enumerate(zip(evaluation, read_lines(pairs), labels, figure, strict=True), 1):
        uid = ev['id']
        assert uid == pair['target_id'] and ev['reference_id'] == pair['reference_id']
        assert i == pair['index'] == label['index'] == int(fig['target_index'])
        assert label['video_id'] == uid.split('/')[1] and label['channel_id'] == pair['target_channel']
        assert pair['target_channel'] != pair['reference_channel']
        assert all(ev[f] == pair[f] for f in ('target_text','reference_text'))
        assert label['format'] == fig['format'] and uid not in info
        info[uid] = dict(index=i, target=uid, reference=ev['reference_id'], format=label['format'],
                         channel=label['channel_id'], raw=ev['target_text'].strip(), frames=ev['num_frames'])
    assert len(info) == len({uid.split('/')[1] for uid in info}) == cfg['pair_count'] == 1000
    assert len({x['channel'] for x in info.values()}) == 175
    assert Counter(x['format'] for x in info.values()) == EXPECTED
    assert cfg['wer']['protocol'] == 'original_corpus_wer' and cfg['wer']['beam_size'] == 5
    return info, cfg


def audit_run(key, folder, info, cfg, check_weights):
    model, ckpt, name, filename = RUNS[key]
    d = folder / name / 'setting2'
    run = load(d / 'run_config.json')
    checkpoint = Path(run['checkpoint'])
    assert checkpoint.name == filename and 'voxdub' in str(checkpoint).lower()
    assert run['manifest_sha256'] == cfg['sha256']['setting2/inference.jsonl']
    if check_weights:
        assert sha(checkpoint) == run['checkpoint_sha256']
    if key.startswith('joint') or key == 'align':
        assert run['sampler']['use_ema'] and run['sampler']['steps'] == 32 and run['sampler']['seed'] == 0
    if key.startswith('joint'):
        train = load(checkpoint.parents[1] / 'run_config.json')
        assert (train['group'], train['batch_conditions'], train['steps']) == (16, 8, 1000)
        assert train['ctc_policy'] == 'off' and train['weights'] == [1.0]*4
        assert run['update'] - train['base_update'] == int(key[5:])
        assert load(d.parent / 'summary.json')['policy'] == 'ema'
    else:
        assert load(d / 'verified.json')['evaluation_sha256'] == cfg['sha256']['setting2/evaluation.jsonl']
    columns, hashes = {}, {}
    for metric, short in FIELDS.items():
        src = d / f'_{short}_results.jsonl'
        rows = read_lines(src)
        hashes[metric] = sha(src)
        index = {r['id']: r for r in rows}
        assert len(rows) == len(index) == 1000 and index.keys() == info.keys()
        columns[metric] = index
    def media(uid):
        wav = d / (uid+'.wav')
        feat = d / 'avhubert_feat' / (uid+'.npy')
        assert wav.stat().st_size > 44 and feat.stat().st_size > 128, uid
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(media, info))
    records = []
    for uid, context in info.items():
        w = columns['WER'][uid]
        assert w['raw_truth'].strip() == context['raw'], (uid, key)
        ref, hyp = w['truth'].split(), w['hypo'].split()
        if 'tokens' in context:
            assert context['tokens'] == ref
        else:
            context['tokens'] = ref
        edits = distance(ref, hyp)
        assert len(ref) and math.isclose(edits/len(ref), w['wer'], abs_tol=1e-7), (uid,key,edits,w)
        sim, emo, av = [columns[m][uid][FIELDS[m]] for m in ('SPKSIM','EMOSIM','AVSync')]
        assert all(math.isfinite(x) and -1 <= x <= 1.000001 for x in (sim, emo, av))
        records.append([sim, edits, emo, av, len(ref)])
    values = np.array(records)
    for j, (m, short) in enumerate(FIELDS.items()):
        summary = load(d / f'_{short}_summary.json')
        actual = values[:,j].sum()/values[:,4].sum() if m == 'WER' else values[:,j].mean()
        assert summary['samples'] == 1000 and abs(actual-summary['value']) < 1e-7, (m, actual, summary)
        if m == 'WER':
            assert values[:,1].sum() == summary['word_errors']
            assert values[:,4].sum() == summary['reference_words'] == cfg['wer']['reference_words'] == 18200
    print(f'{model} {ckpt}: {len(values)} matched, {int(values[:,1].sum())} edits', flush=True)
    return values, dict(run=name, checkpoint=filename, checkpoint_sha256=run['checkpoint_sha256'],
                        metric_sha256=hashes, samples=len(records), wav_and_features_checked=True)


def aggregate(info, data, out):
    keys = list(data)
    rows = list(info.values())
    arr = np.stack([data[k] for k in keys], axis=1)
    # 4 numerators, total script words and clip count per model.
    arr = np.concatenate((arr, np.ones_like(arr[:,:,:1])), axis=2)
    def percent(a):
        return 100 * a[..., :4] / a[..., [5, 4, 5, 5]]
    scores, intervals, deltas, selected, full = [], [], [], [], {}
    for g, fmt in enumerate(['All', *EXPECTED]):
        ids = [i for i, r in enumerate(rows) if fmt == 'All' or r['format'] == fmt]
        channels, group = np.unique([rows[i]['channel'] for i in ids], return_inverse=True)
        block = np.zeros((len(channels), len(keys), 6))
        np.add.at(block, group, arr[ids])
        totals = block.sum(axis=0)
        point = percent(totals)
        # Sample entire target channels with replacement, keeping pairing across models.
        rng = np.random.default_rng(SEED+g)
        n = len(channels)
        counts = rng.multinomial(n, np.full(n, 1/n), size=REPS)
        boot = percent((counts @ block.reshape(n,-1)).reshape(REPS, len(keys), 6))
        assert np.isfinite(boot).all()
        for i, key in enumerate(keys):
            model, ckpt = RUNS[key][:2]
            row = dict(format=fmt, clips=len(ids), channels=n, words=int(totals[i,4]), key=key, model=model,
                       checkpoint=ckpt, edits=int(totals[i,1]))
            row.update({m: f'{point[i,j]:.8f}' for j,m in enumerate(FIELDS)})
            scores.append(row)
            if fmt == 'All':
                full[key] = {m: point[i,j] for j,m in enumerate(FIELDS)}
            for j,m in enumerate(FIELDS):
                lo, hi = np.percentile(boot[:,i,j], [2.5, 97.5])
                intervals.append(dict(format=fmt, key=key, metric=m, score=point[i,j], low=lo, high=hi))
        for j,m in enumerate(FIELDS):
            change = boot[:,1,j] - boot[:,0,j]
            lo, hi = np.percentile(change,[2.5,97.5])
            deltas.append(dict(format=fmt, metric=m, after_500=point[0,j], after_1000=point[1,j],
                               delta_1000_minus_500=point[1,j]-point[0,j], low=lo, high=hi))
    for fmt, metric in PANELS.items():
        rivals = sorted(BASELINES, key=lambda k:full[k][metric], reverse=metric!='WER')[:2]
        for ours in keys[:2]:
            for k in (ours,*rivals):
                a = next(r for r in intervals if (r['format'],r['metric'],r['key']) == (fmt,metric,k))
                selected.append(dict(variant=ours, **a, clips=EXPECTED[fmt], model=RUNS[k][0], checkpoint=RUNS[k][1]))
    for k in keys:
        subset = [r for r in scores if r['key'] == k and r['format'] != 'All']
        assert len(subset) == 8 and sum(r['clips'] for r in subset) == 1000
        assert sum(r['words'] for r in subset) == 18200
        for m in FIELDS:
            weight = 'words' if m == 'WER' else 'clips'
            check = sum(r[weight]*float(r[m]) for r in subset)/sum(r[weight] for r in subset)
            assert abs(check-full[k][m]) < 1e-7
    write(out/'scores.csv', scores)
    write(out/'intervals.csv', intervals)
    write(out/'paired-deltas.csv', deltas)
    write(out/'panels.csv', selected)
    write(out/'clip-scores.csv', [
        dict(index=r['index'],target=r['target'],reference=r['reference'],format=r['format'],channel=r['channel'],
             key=k, SPKSIM=v[0],edits=int(v[1]),EMOSIM=v[2],AVSync=v[3],words=int(v[4]))
        for i,r in enumerate(rows) for k in keys for v in (data[k][i],)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=DEFAULT_ROOT)
    parser.add_argument('--out',type=Path,default=DEFAULT_OUT)
    parser.add_argument('--check-weights',action='store_true',help='Rehash checkpoint binaries as well as score files.')
    args=parser.parse_args()
    folder=args.root/'results_v4_margin100_listening1000'
    args.out.mkdir(exist_ok=True,parents=True)
    info, cfg=get_manifest(args.root,folder)
    data, audit={},{}
    for k in RUNS:
        data[k], audit[k] = audit_run(k,folder,info,cfg,args.check_weights)
    aggregate(info,data,args.out)
    log = dict(setting=cfg['setting'], pairs=cfg['pair_count'], hashes=cfg['sha256'], labels_sha256=LABEL_SHA,
               wer=cfg['wer'], runs=audit, weights_rehashed=args.check_weights, groups=EXPECTED,
               bootstrap=dict(unit='target channel', seed=SEED, repeats=REPS, percentiles=[2.5,97.5]))
    (args.out/'audit.json').write_text(json.dumps(log,indent=2)+'\n')


if __name__=='__main__':
    main()
