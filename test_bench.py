import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from urllib.error import HTTPError

import bench


class BenchmarkTests(unittest.TestCase):
    def test_resume_requires_complete_successful_result(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            bench.write_json(folder / 'trial.meta.json', {'status': 'running', 'requests': 4})
            bench.write_json(folder / 'trial.json', {'completed': 4, 'mean_tpot_ms': 50})
            self.assertFalse(bench.trial_complete(folder, 'trial', 4))
            bench.write_json(folder / 'trial.meta.json', {'status': 'ok', 'requests': 4})
            self.assertTrue(bench.trial_complete(folder, 'trial', 4))
            self.assertFalse(bench.trial_complete(folder, 'trial', 8))
            (folder / 'trial.json').write_text('{')
            self.assertFalse(bench.trial_complete(folder, 'trial', 4))

    def test_cache_reset_retries_busy_cache(self):
        with patch.object(bench, 'fetch', side_effect=['{"success":false}', '{"success":true}']) as fetch, \
                patch.object(bench.time, 'sleep'):
            bench.reset_cache('http://localhost')
        self.assertEqual(fetch.call_count, 2)

    def test_cache_reset_rejects_unsuccessful_http_200(self):
        with patch.object(bench, 'fetch', return_value='{"success":false}'), \
                patch.object(bench.time, 'sleep'):
            with self.assertRaisesRegex(RuntimeError, 'non riuscito'):
                bench.reset_cache('http://localhost')

    def test_cache_reset_reports_missing_dev_route(self):
        error = HTTPError('http://localhost/reset_prefix_cache', 404, 'Not Found', {}, None)
        with patch.object(bench, 'fetch', side_effect=error):
            with self.assertRaisesRegex(RuntimeError, 'VLLM_SERVER_DEV_MODE=1'):
                bench.reset_cache('http://localhost')

    def test_ranking_excludes_failed_and_incomplete_repetitions(self):
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp)
            for profile, completed, repetitions in [('good', 4, 2), ('failed', 3, 2), ('partial', 4, 1)]:
                folder = out / profile
                folder.mkdir()
                for rep in range(repetitions):
                    stem = folder / f'2048-cold-r{rep}'
                    bench.write_json(stem.with_suffix('.meta.json'), dict(
                        profile=profile, workload='2048-cold', repeats=2,
                        requests=4, status='ok'))
                    bench.write_json(stem.with_suffix('.json'), dict(completed=completed,
                        mean_tpot_ms=50, output_throughput=18, mean_ttft_ms=100))
            with contextlib.redirect_stdout(io.StringIO()):
                bench.summarize(out)
            ranking = json.loads((out / 'ranking.json').read_text())
            self.assertEqual([r['profile'] for r in ranking], ['good'])
            self.assertEqual(ranking[0]['decode_tok_s'], 20)
            self.assertTrue((out / 'summary.csv').exists())

    def test_user_profile_preserves_supplied_configuration(self):
        model, flags = bench.profiles(65536)['user-fp8-mtp']
        self.assertEqual(model, 'Qwen/Qwen3.8-27B-FP8')
        self.assertEqual(flags[flags.index('--max-model-len') + 1], '131072')
        self.assertEqual(flags[flags.index('--performance-mode') + 1], 'interactivity')
        spec = json.loads(flags[flags.index('--speculative-config') + 1])
        self.assertEqual(spec, {'method': 'mtp', 'num_speculative_tokens': 3})
        self.assertNotIn('--max-num-seqs', flags)


if __name__ == '__main__':
    unittest.main()
