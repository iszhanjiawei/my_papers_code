"""Run the official single-draw GRID word error evaluation on both protocols."""
import argparse
from contextlib import ExitStack
import fcntl
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time
from types import SimpleNamespace

import jiwer

from aligndit.script.eval.grid_s1_common import (
    identity, load_rows, metric_summary, normalize_text, publish, read, sha,
    validate_text_conditioning,
)
from aligndit.script.eval.run_grid_s1 import workers


PROJECT = Path(__file__).resolve().parents[3]
AUK_PROJECT = PROJECT.with_name(PROJECT.name.removesuffix('_grpo_awm_text'))
AUK_EVAL = AUK_PROJECT / 'runs/eval_grid_auk_100k_20261210'
PREVIOUS_EVAL = PROJECT / 'runs/grid_six_word_awm_no_q_834_fourlane/formal_grid_eval_101000'
BASE_SHA = 'c39c66a7484c15974597df7ed038b499018bf4a9c74aa3f2848f8d0f3c6b3937'
PREVIOUS_SHA = '8000f81266723e7372d975d34460730e12f3536b1394f199512f7755b4690080'
SETTINGS = {'s1': '0,1', 's2': '2,3'}
GENERATION = dict(seed=0, nfe=32, ode='euler', epss=True, sway=-1,
                  cfg_text=5, cfg_video=2, batch_size=1)
N_SHARDS = 8


def require(value, message):
    if not value:
        raise ValueError(message)


def check_and_summarize(directory, rows, manifest_hash, baseline, wanted_sha, step, setting):
    protocol = read(directory / 'protocol.json')
    inference = read(directory / 'inference_summary.json')
    require(protocol['checkpoint']['sha256'] == wanted_sha and protocol['checkpoint']['update'] == step
            and protocol['checkpoint']['weights'] == 'EMA', f'Unexpected EMA in {directory}')
    require(protocol['requested_count'] == len(rows) == 3274 and not protocol['partial_smoke_test']
            and inference['complete'] and not inference['partial_smoke_test']
            and inference['count'] == len(rows), f'Incomplete GRID evaluation in {directory}')
    require(protocol['generation'] == GENERATION and protocol['manifest_sha256'] == manifest_hash
            and protocol['text_conditioning'] == 'target-only', f'Changed evaluation protocol in {directory}')
    for field in ('protocol', 'reference', 'reference_pairs_sha256', 'generation',
                  'cache_completion_sha256', 'normalization_sha256', 'config', 'text_conditioning'):
        require(protocol.get(field) == baseline.get(field), f'{directory}: {field} differs from AuK 100k')
    digest = sha(directory / 'protocol.json')
    require(inference['protocol_sha256'] == digest and inference['protocol'] == protocol['protocol'],
            f'Inference/contract mismatch in {directory}')
    refs = {}
    if setting == 's2':
        pairs_file = directory / 'reference_pairs.json'
        require(sha(pairs_file) == protocol['reference_pairs_sha256'], 'Stale S2 reference pairs')
        refs = {x['id']: x['reference_id'] for x in read(pairs_file)['pairs']}
        require(len(refs) == len(rows), 'Incomplete or duplicate reference pairs')
    ids = [identity(r) for r in rows]
    require([r['id'] for r in inference['outputs']] == ids, 'Inference IDs or order changed')
    for row, record in zip(rows, inference['outputs']):
        require(record['text_conditioning'] == 'target-only' and record['model_text'] == row['text']
                and record['protocol_sha256'] == digest and record['samples'] == row['original_num_samples'],
                f'Bad inference record for {record["id"]}')
        if setting == 's2':
            require(record['reference_id'] == refs[record['id']], 'Different reference used at inference')
    inference_hash = sha(directory / 'inference_summary.json')
    all_results = []
    for shard in range(N_SHARDS):
        results = [json.loads(x) for x in (directory / f'wer_shard{shard}.jsonl').read_text(
            encoding='utf-8').splitlines() if x]
        summary = read(directory / f'wer_shard{shard}_summary.json')
        require([r['id'] for r in results] == ids[shard::N_SHARDS],
                f'WER identity or order mismatch in {directory} shard {shard}')
        require(summary['inference_summary_sha256'] == inference_hash and summary['nshard'] == N_SHARDS
                and all(summary[k] == v for k, v in metric_summary(results, 'wer').items()),
                f'WER shard summary mismatch in {directory} shard {shard}')
        for item, row in zip(results, rows[shard::N_SHARDS]):
            truth = normalize_text(row['text'])
            hypo = normalize_text(item['raw_hypo'])
            counts = jiwer.process_words(truth, hypo)
            require(item['truth'] == truth and normalize_text(item['raw_truth']) == truth
                    and item['hypo'] == hypo and item['reference_word_count'] == len(truth.split()) == 6
                    and item['word_edit_distance'] == counts.substitutions + counts.deletions + counts.insertions,
                    f'WER mismatch for {item["id"]}')
        all_results.extend(results)
    total = metric_summary(all_results, 'wer')
    require(total['reference_word_count'] == 19644, 'Wrong formal corpus word count')
    return dict(utterances=total['count'], words=total['reference_word_count'],
                edits=total['word_edit_distance'], wer_pct=100*total['wer'], checkpoint=protocol['checkpoint'])


def build_report(root, cache, checkpoint, step):
    rows, _ = load_rows(cache)
    manifest_hash = sha(cache / 'manifests/val.jsonl')
    new_sha = sha(checkpoint)
    result = {}
    for setting in SETTINGS:
        parent = read(AUK_EVAL / setting / 'protocol.json')
        assets = read(AUK_EVAL / setting / 'metric_assets.json')['assets']
        sources = (('auk100k', AUK_EVAL, BASE_SHA, 100000),
                   ('previous_rl1000', PREVIOUS_EVAL, PREVIOUS_SHA, 101000),
                   ('new_rl', root, new_sha, step))
        each = {}
        for label, base, wanted_sha, update in sources:
            directory = base / setting
            require(read(directory/'metric_assets.json')['assets'] == assets, 'Changed evaluation model assets')
            each[label] = check_and_summarize(directory, rows, manifest_hash, parent, wanted_sha, update, setting)
        gain = each['previous_rl1000']['edits'] - each['new_rl']['edits']
        each['improvement_vs_previous_rl_pp'] = 100 * gain / 19644
        each['improved_at_least_1pp'] = 100 * gain >= 19644
        each['improvement_vs_auk100k_pp'] = each['auk100k']['wer_pct'] - each['new_rl']['wer_pct']
        result[setting] = each
    return dict(complete=True, settings=result, seed=0, manifest_sha256=manifest_hash,
                both_settings_improved_at_least_1pp=all(d['improved_at_least_1pp'] for d in result.values()))


def run_setting(setting, root, checkpoint, step, cache):
    directory = root / setting
    directory.mkdir(exist_ok=True)
    validate_text_conditioning(setting, 'target-only', directory)
    if setting == 's2':
        from aligndit.script.eval.grid_s2_common import prepare_pairs
        prepare_pairs(cache, directory)
    args = SimpleNamespace(setting=setting, text_conditioning='target-only', checkpoint=checkpoint,
                           step=step, output_dir=directory, gpus=SETTINGS[setting], workers_per_gpu=4, limit=None)
    check = [sys.executable, '-u', '-m', 'aligndit.script.eval.eval_grid_s1', '--setting', setting,
             '--text-conditioning', 'target-only', '--output-dir', str(directory), '--nshard', str(N_SHARDS)]
    for stage in ('infer', 'verify', 'audit', 'wer'):
        publish(directory/'pipeline_status.json', dict(stage=stage, complete=False, pid=os.getpid()))
        if stage in ('infer', 'wer'):
            workers(args, stage)
        else:
            subprocess.run([*check, '--task', stage], check=True)
    publish(directory/'pipeline_status.json', dict(stage='wer', complete=True, pid=os.getpid()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment', required=True, type=Path)
    parser.add_argument('--checkpoint', required=True, type=Path)
    parser.add_argument('--setting', choices=SETTINGS, help=argparse.SUPPRESS)
    args = parser.parse_args()
    checkpoint = args.checkpoint.resolve(strict=True)
    match = re.fullmatch(r'model_(\d+)\.pt', checkpoint.name)
    if match is None:
        parser.error('Expected an inference EMA named model_<update>.pt')
    step = int(match.group(1))
    experiment = args.experiment.resolve(strict=True)
    root = experiment / 'formal_wer'
    root.mkdir(exist_ok=True)
    cache = Path(os.environ.get('ROOT_PREFIX', '') + '/zjw524/projects/data/GRID_svae1000k_sample_seed666_fp32')
    def terminate(signum, frame):
        raise KeyboardInterrupt(f'Received signal {signum}')
    signal.signal(signal.SIGTERM, terminate)
    if args.setting:
        run_setting(args.setting, root, checkpoint, step, cache)
        return
    with (root/'.lock').open('a') as lock, ExitStack() as handles:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        jobs = []
        try:
            for setting in SETTINGS:
                log = handles.enter_context((root/f'{setting}.log').open('a'))
                command = [sys.executable, '-u', '-m', 'aligndit.rl_grid_word_local.formal_wer',
                           '--experiment', str(experiment), '--checkpoint', str(checkpoint), '--setting', setting]
                jobs.append(subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                                             env=dict(os.environ, PYTHONUTF8='1')))
            while any(p.poll() is None for p in jobs):
                if any(p.returncode not in (None, 0) for p in jobs):
                    raise RuntimeError('Formal GRID evaluation failed; see the per-setting log')
                time.sleep(2)
            if any(p.returncode for p in jobs):
                raise RuntimeError('Formal GRID evaluation failed; see the per-setting log')
        finally:
            for job in jobs:
                if job.poll() is None:
                    job.terminate()
            for job in jobs:
                job.wait()
        report = build_report(root, cache, checkpoint, step)
        publish(root/'summary.json', report)
        print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
