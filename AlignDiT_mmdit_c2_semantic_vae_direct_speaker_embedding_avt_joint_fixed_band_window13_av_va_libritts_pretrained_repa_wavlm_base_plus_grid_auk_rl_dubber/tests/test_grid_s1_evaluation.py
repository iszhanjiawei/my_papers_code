import contextlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from aligndit.script.eval.eval_grid_s1 import audit_assets, merge
from aligndit.script.eval.grid_s1_common import GRID_METRICS, identity, metric_summary, normalize_text, publish, read, sha
from aligndit.script.eval.grid_eval_inputs import word_edit_counts


class GridS1EvaluationTests(unittest.TestCase):
    def test_asset_audit_requires_only_three_models(self):
        with TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
            root = Path(directory)
            args = SimpleNamespace(output_dir=root, setting='s1', asr_ckpt=root,
                                   wavlm_ckpt=root/'wavlm', wavlm_base_ckpt=root/'wavlm_base',
                                   avhubert_checkpoint=root/'avhubert')
            filenames = ('wavlm', 'wavlm_base', 'avhubert', 'model.bin', 'config.json',
                         'tokenizer.json', 'vocabulary.json', 'preprocessor_config.json')
            for name in filenames:
                (root/name).write_text(name)
            with patch('subprocess.check_output', return_value='test-revision'), patch('importlib.metadata.version', return_value='1'):
                audit_assets(args)
            result = read(root/'metric_assets.json')
            self.assertEqual({Path(entry['path']).name for entry in result['assets']}, set(filenames))
            self.assertNotIn('funasr', result['versions'])

    def test_three_metric_merge_and_historical_report_preservation(self):
        with TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
            root = Path(directory)
            publish(root/'protocol.json', {'checkpoint': {'update': 100000}})
            publish(root/'inference_summary.json', {})
            publish(root/'metric_assets.json', {})
            text = 'bin white by a two again'
            row = {'audio_relative_path': 'val/s1/clip.wav', 'utterance_key': 'grid/s1/clip', 'text': text}
            expected = {'sim': 0.8, 'wer': 0.0, 'avsync': 0.7}
            self.assertEqual(set(GRID_METRICS), set(expected))
            for task, value in expected.items():
                entry = {'id': identity(row), task: value}
                if task == 'wer':
                    entry.update(raw_truth=text, raw_hypo=text, word_edit_distance=0, reference_word_count=6)
                (root/f'{task}_shard0.jsonl').write_text(json.dumps(entry) + '\n')
                publish(root/f'{task}_shard0_summary.json', {**metric_summary([entry], task), 'nshard': 1,
                        'inference_summary_sha256': sha(root/'inference_summary.json')})
            args = SimpleNamespace(output_dir=root, setting='s1', limit=1, nshard=1)
            merge(args, [row])
            path = root/'evaluation_summary.json'
            report = read(path)
            self.assertEqual({task: result[task] for task, result in report['metrics'].items()}, expected)
            self.assertNotIn('emosim', report['references'])
            report['metrics']['emosim'] = {'emosim': 0.84}
            report['references']['emosim'] = 'archived definition'
            publish(path, report)
            digest = sha(path)
            audit_assets(args)
            merge(args, [row])
            self.assertEqual(sha(path), digest)

    def test_formatting_is_normalized_symmetrically(self):
        truth = 'bin white by a two again'
        hypothesis = '  BIN, White by A ２ again!\n'
        self.assertEqual(normalize_text(truth), normalize_text(hypothesis))
        self.assertEqual(word_edit_counts(normalize_text(truth), normalize_text(hypothesis)), (0, 6))

    def test_letter_a_is_not_an_article_to_drop(self):
        self.assertEqual(normalize_text('lay green at a 0 now'), 'lay green at a zero now')
        self.assertEqual(normalize_text('B2'), 'b two')

    def test_recognition_errors_are_preserved(self):
        self.assertEqual(word_edit_counts(normalize_text('lay green at a two now'), normalize_text('late green at a two now')), (1, 6))
        self.assertEqual(word_edit_counts('bin white by a two again', ''), (6, 6))

    def test_corpus_wer_is_not_mean_sentence_wer(self):
        rows = [{'id': 'val/s1/x', 'wer': 1.0, 'word_edit_distance': 1, 'reference_word_count': 1},
                {'id': 'val/s2/x', 'wer': 0.0, 'word_edit_distance': 0, 'reference_word_count': 6}]
        self.assertEqual(metric_summary(rows, 'wer')['wer'], 1/7)
        self.assertEqual(metric_summary(rows, 'wer')['reference_word_count'], 7)

    def test_full_identity_disambiguates_same_basename(self):
        for speaker in ('s1', 's2'):
            row = {'audio_relative_path': f'val/{speaker}/same.wav', 'utterance_key': f'grid/{speaker}/same'}
            self.assertEqual(identity(row), f'val/{speaker}/same')
        with self.assertRaises(ValueError):
            identity({'audio_relative_path': '../bad.wav', 'utterance_key': 'grid/bad'})

    def test_incomplete_or_duplicate_metric_results_fail(self):
        with self.assertRaises(ValueError):
            metric_summary([], 'sim')
        with self.assertRaises(ValueError):
            metric_summary([{'id': 'x', 'sim': 1}, {'id': 'x', 'sim': 1}], 'sim')


if __name__ == '__main__':
    unittest.main()
