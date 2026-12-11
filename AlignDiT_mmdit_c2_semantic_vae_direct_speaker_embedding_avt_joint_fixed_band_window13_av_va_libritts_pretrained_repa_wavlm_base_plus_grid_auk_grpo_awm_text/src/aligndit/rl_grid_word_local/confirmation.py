"""Confirm a locked candidate EMA on the 1,222 GRID RL-dev targets outside quick validation."""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import re
from pathlib import Path
from types import SimpleNamespace

import torch

from aligndit.rl.awm_model import BASE_UPDATE, CHECKPOINT_SHA256, CONFIG_NAME, build_source, default_checkpoint
from aligndit.rl.experiment_data import PAIR_SHA256, formal_dev_pairs, read_splits, with_protocol
from aligndit.rl_six.six_word_reward import SixWordRewardScorer
from aligndit.rl_six.train import metrics
from aligndit.rl_six_fourlane.parallel import FourLanePool, collect_rollouts
from aligndit.script.eval.grid_s1_common import sha
from aligndit.script.eval.infer_celebvdub_semantic_vae_s1 import build_model


PRIOR_SHA256 = '8000f81266723e7372d975d34460730e12f3536b1394f199512f7755b4690080'
IDENTITY_KEYS = ('target_key', 'target_text', 'reference_key', 'protocol')
CORE = Path(__file__).resolve().parents[1]


def _read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def _publish(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    os.replace(tmp, path)


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode('utf-8')).hexdigest()


def _key(row):
    return tuple(row[k] for k in IDENTITY_KEYS)


def confirmation_pairs(dev, quick_files):
    quick = formal_dev_pairs(dev, 256, 666)
    expected = sorted(_key(row) for row in quick)
    for quick_file in quick_files:
        if sorted(_key(row) for row in _read(quick_file)) != expected:
            raise ValueError(f'Quick-validation identities changed: {quick_file}')
    excluded = {p['target_key'] for p in quick}
    kept = sorted((p for p in dev if p['target_key'] not in excluded), key=lambda p: p['target_key'])
    if len(excluded) != 256 or len(kept) != 1222 or len({p['target_key'] for p in kept}) != 1222:
        raise ValueError('Expected exactly 256 quick and 1,222 distinct unused validation targets')
    return [dict(with_protocol(row, protocol), focus_words_checked_on_real=[])
            for row in kept for protocol in ('s1', 's2')]


def _checkpoint(path):
    path = path.resolve(strict=True)
    match = re.fullmatch(r'model_(\d+)\.pt', path.name)
    if not match:
        raise ValueError(f'Expected a model_UPDATE.pt EMA milestone: {path}')
    return {'path': str(path), 'sha256': sha(path), 'update': int(match.group(1)),
            'speaker_contract_sha256': sha(path.parent / 'speaker_training_contract.json')}


def _verify_groups(groups, pairs):
    if len(groups) != len(pairs) or any(_key(g) != _key(p) for g, p in zip(groups, pairs)):
        raise ValueError('Wrong identities in confirmation chunk')
    for group in groups:
        rows = group['candidates']
        if (len(rows) != 1 or rows[0]['seed'] != 0 or rows[0]['words'] != 6
                or rows[0]['edits'] != sum(rows[0][k] for k in ('substitutions', 'deletions', 'insertions'))):
            raise ValueError(f"Unexpected confirmation candidate for {group['target_key']}")


@torch.no_grad()
def _evaluate(label, checkpoint, pairs, source, scorer, pool, folder, protocol_hash):
    if label != 'base_100k':
        # Use the same step/contract/EMA-state checks as the official evaluator.
        loaded = build_model(CORE / 'config' / CONFIG_NAME, Path(checkpoint['path']), checkpoint['update'],
                             torch.device('cpu'))
        source.model.load_state_dict(loaded.state_dict(), strict=True)
        del loaded
    groups = []
    for offset in range(0, len(pairs), 64):
        batch = pairs[offset:offset + 64]
        path = folder / label / f'chunk_{offset:04d}.json'
        if path.exists():
            chunk = _read(path)
            if chunk['protocol_sha256'] != protocol_hash or chunk['checkpoint_sha256'] != checkpoint['sha256']:
                raise ValueError(f'Confirmation checkpoint/protocol changed: {path}')
            rows = chunk['groups']
            _verify_groups(rows, batch)
        else:
            jobs = [(p, [0]) for p in batch]
            rows = [g for _, _, g in collect_rollouts(source, scorer, jobs, 32, False, pool)]
            _verify_groups(rows, batch)
            _publish(path, {'checkpoint_sha256': checkpoint['sha256'], 'protocol_sha256': protocol_hash,
                            'groups': rows})
        groups.extend(rows)
        print(f'confirmation {label} {len(groups)}/{len(pairs)}', flush=True)
    protocol_metrics = {s: metrics([g['candidates'][0] for g in groups if g['protocol'] == s])
                        for s in ('s1', 's2')}
    return {'checkpoint': checkpoint, 'targets_per_setting': 1222, 'protocol_metrics': protocol_metrics}


def _summary(results):
    wer = {label: {s: data['protocol_metrics'][s]['corpus_wer_pct'] for s in ('s1', 's2')}
           for label, data in results.items()}
    improvements = {label: {s: wer[label][s] - wer['selected'][s] for s in ('s1', 's2')}
                    for label in ('base_100k', 'prior_1000')}
    return {'targets_per_setting': 1222, 'candidate_seed': 0, 'results': results, 'wer_pct': wer,
            'improvement_pp': improvements, 'substantial_threshold_pp_each_setting': 1.0,
            'substantial_vs_prior': min(improvements['prior_1000'].values()) >= 1.0}


def run(args, folder):
    _, dev = read_splits(args.data_root)
    pairs = confirmation_pairs(dev, [p.parent.parent / 'dev_targets.json' for p in
                                     (args.prior_checkpoint, args.checkpoint)])
    models = {label: _checkpoint(p) for label, p in (
        ('base_100k', default_checkpoint(args.data_root)), ('prior_1000', args.prior_checkpoint),
        ('selected', args.checkpoint))}
    if (models['base_100k']['sha256'] != CHECKPOINT_SHA256 or models['base_100k']['update'] != BASE_UPDATE
            or models['prior_1000']['sha256'] != PRIOR_SHA256 or models['prior_1000']['update'] != BASE_UPDATE + 1000
            or models['selected']['update'] <= BASE_UPDATE):
        raise ValueError('Unexpected confirmation weight identity')
    if len({m['speaker_contract_sha256'] for m in models.values()}) != 1:
        raise ValueError('Speaker training contracts differ')
    scorer_root = args.data_root / 'faster-whisper-large-v3'
    assets = {name: sha(scorer_root / name) for name in ('model.bin', 'tokenizer.json', 'config.json')}
    sources = ['rl_grid_word_local/confirmation.py', 'rl_six/six_word_worker.py', 'rl_six/six_word_reward.py',
               'rl_six/train.py', 'rl/awm_model.py', 'rl/train_awm.py', 'rl_six_fourlane/parallel.py',
               'script/eval/grid_s1_common.py', 'config/' + CONFIG_NAME]
    protocol = {'models': models, 'data_root': str(args.data_root), 'train_dev_pair_sha256': PAIR_SHA256,
                'conditions_sha256': _digest(pairs), 'condition_count': len(pairs), 'candidate_seed': 0,
                'nfe': 32, 'devices': args.devices, 'quick_dev_seed': 666, 'quick_targets_excluded': 256,
                'sources': {p: sha(CORE / p) for p in sources}, 'whisper_assets': assets}
    stamp = folder / 'protocol.json'
    if stamp.exists() and _read(stamp) != protocol:
        raise ValueError('This confirmation folder already belongs to different checkpoints or conditions')
    _publish(stamp, protocol)
    protocol_hash = _digest(protocol)
    _publish(folder / 'targets.json', pairs)
    options = SimpleNamespace(seed=666, data_root=args.data_root,
                              checkpoint=Path(models['base_100k']['path']), devices=args.devices)
    device = torch.device(args.devices[0])
    torch.cuda.set_device(device)
    torch.manual_seed(options.seed)
    torch.set_float32_matmul_precision('high')
    source = build_source(args.data_root, device, options.checkpoint)
    source.model.eval().requires_grad_(False)
    scorer = SixWordRewardScorer(args.data_root, None, device)
    try:
        with FourLanePool(options, source.model) as pool:
            results = {label: _evaluate(label, checkpoint, pairs, source, scorer, pool, folder, protocol_hash)
                       for label, checkpoint in models.items()}
    finally:
        scorer.close()
    summary = _summary(results)
    summary['protocol_sha256'] = protocol_hash
    _publish(folder / 'summary.json', summary)
    print(json.dumps(summary['wer_pct']), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment', required=True, type=Path)
    parser.add_argument('--checkpoint', required=True, type=Path)
    parser.add_argument('--prior-checkpoint', required=True, type=Path)
    parser.add_argument('--data-root', type=Path, default=Path(os.getenv('ROOT_PREFIX', '') + '/zjw524/projects/data'))
    parser.add_argument('--devices', nargs=4, default=[f'cuda:{i}' for i in range(4)])
    args = parser.parse_args()
    args.data_root = args.data_root.resolve(strict=True)
    args.checkpoint = args.checkpoint.resolve(strict=True)
    args.prior_checkpoint = args.prior_checkpoint.resolve(strict=True)
    if len(set(args.devices)) != 4 or any(not re.fullmatch(r'cuda:\d+', x) for x in args.devices):
        parser.error('Specify four distinct CUDA devices')
    folder = args.experiment.resolve(strict=True) / 'confirmation'
    folder.mkdir(exist_ok=True)
    with (folder / '.run.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args, folder)


if __name__ == '__main__':
    main()
