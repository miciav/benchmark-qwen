#!/usr/bin/env python3
"""Sequential vLLM Docker benchmark for a single-user GB10 workstation."""
import argparse
import csv
import fcntl
import datetime as dt
import json
import os
from pathlib import Path
import shlex
import shutil
import signal
import socket
import statistics
import subprocess as sp
import sys
import time
import urllib.request
import urllib.error
import uuid

ROOT = Path(__file__).resolve().parent
BASE = ['--tensor-parallel-size', '1', '--gpu-memory-utilization', '0.90',
        '--enable-auto-tool-choice', '--tool-call-parser', 'qwen3_coder',
        '--reasoning-parser', 'qwen3', '--mm-encoder-tp-mode', 'data']


def profiles(context):
    tuned = ['--max-model-len', str(context), '--max-num-seqs', '4',
             '--enable-prefix-caching', '--enable-chunked-prefill']
    batch = ['--max-num-batched-tokens', '8192']
    kv = ['--kv-cache-dtype', 'fp8']
    mtp = lambda n: ['--speculative-config', json.dumps(
        {'method': 'mtp', 'num_speculative_tokens': n})]
    quick = tuned + batch + ['--performance-mode', 'interactivity', '--optimization-level', '2']
    return {
        'quick-bf16': (None, quick),
        'quick-fp8': ('Qwen/Qwen3.8-27B-FP8', quick),
        'quick-fp8-mtp': ('Qwen/Qwen3.8-27B-FP8', quick + mtp(3)),
        'quick-nvfp4': ('Inferact/Qwen3.8-27B-NVFP4', quick),
        'quick-nvfp4-mtp': ('Inferact/Qwen3.8-27B-NVFP4', quick + mtp(3)),
        'baseline': (None, []),
        'single-2k': (None, tuned + ['--max-num-batched-tokens', '2048']),
        'single-8k': (None, tuned + batch),
        'single-16k': (None, tuned + ['--max-num-batched-tokens', '16384']),
        'mtp-1': (None, tuned + batch + mtp(1)),
        'mtp-2': (None, tuned + batch + mtp(2)),
        'mtp-3': (None, tuned + batch + mtp(3)),
        'kv-fp8': (None, tuned + batch + kv),
        'interactive': (None, tuned + batch + ['--performance-mode', 'interactivity', '--optimization-level', '2']),
        'user-fp8-mtp': ('Qwen/Qwen3.8-27B-FP8', [
            '--max-model-len', '131072', '--kv-cache-dtype', 'fp8',
            '--enable-prefix-caching'] + mtp(3) + [
            '--performance-mode', 'interactivity', '--optimization-level', '2']),
        'weights-fp8': ('Qwen/Qwen3.8-27B-FP8', tuned + batch),
        'weights-nvfp4': ('Inferact/Qwen3.8-27B-NVFP4', tuned + batch),
        'nvfp4-mtp-3': ('Inferact/Qwen3.8-27B-NVFP4', tuned + batch + mtp(3)),
    }


def run(cmd, timeout=120, check=True):
    return sp.run(cmd, text=True, stdout=sp.PIPE, stderr=sp.STDOUT,
                  timeout=timeout, check=check).stdout


def fetch(base, endpoint, method='GET'):
    with urllib.request.urlopen(urllib.request.Request(base + endpoint, method=method),
                                timeout=15) as response:
        return response.read().decode()


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2) + '\n')


def reset_cache(base):
    """Require a confirmed reset; HTTP 200 alone is not sufficient."""
    for attempt in range(5):
        try:
            result = json.loads(fetch(base, '/reset_prefix_cache', method='POST'))
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                raise RuntimeError('Route /reset_prefix_cache assente: avviare il container '
                                   'con -e VLLM_SERVER_DEV_MODE=1') from exc
            raise
        if result.get('success') is True:
            return
        if attempt < 4:
            time.sleep(1)
    raise RuntimeError('Reset prefix cache non riuscito: il server mantiene blocchi occupati')


def trial_complete(folder, stem, requests):
    try:
        meta = json.loads((folder / (stem + '.meta.json')).read_text())
        data = json.loads((folder / (stem + '.json')).read_text())
        return (meta.get('status') == 'ok' and meta.get('requests') == requests
                and data.get('completed') == requests
                and data.get('mean_tpot_ms', 0) > 0)
    except (OSError, ValueError, TypeError):
        return False


def summarize(out):
    rows = []
    for path in sorted(out.glob('*/*.meta.json')):
        meta = json.loads(path.read_text())
        raw = path.with_name(path.name.replace('.meta.json', '.json'))
        row = dict(meta)
        if raw.exists():
            data = json.loads(raw.read_text())
            row.update({k: data.get(k) for k in (
                'completed', 'output_throughput', 'mean_ttft_ms', 'median_ttft_ms',
                'mean_tpot_ms', 'median_tpot_ms', 'p95_ttft_ms', 'p95_e2el_ms')})
            tpot = data.get('mean_tpot_ms', 0)
            row['decode_tok_s'] = 1000 / tpot if tpot and tpot > 0 else None
            row['valid'] = (meta['status'] == 'ok' and data.get('completed') == meta['requests']
                            and bool(tpot and tpot > 0))
        else:
            row['valid'] = False
        rows.append(row)
    if not rows:
        return
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with (out / 'summary.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    groups = {}
    for row in rows:
        groups.setdefault((row['workload'], row['profile']), []).append(row)
    rankings = []
    for (workload, profile), group in groups.items():
        if len(group) != group[0]['repeats'] or not all(r['valid'] for r in group):
            continue
        rankings.append(dict(workload=workload, profile=profile,
            decode_tok_s=statistics.median(r['decode_tok_s'] for r in group),
            output_tok_s=statistics.median(r['output_throughput'] for r in group),
            ttft_ms=statistics.median(r['mean_ttft_ms'] for r in group)))
    rankings.sort(key=lambda r: (r['workload'], -r['decode_tok_s']))
    write_json(out / 'ranking.json', rankings)
    print('\nClassifica per workload (mediane delle ripetizioni complete):', flush=True)
    for r in rankings:
        print(f"{r['workload']:16} {r['profile']:20} decode {r['decode_tok_s']:7.2f} tok/s"
              f" | incl. prefill {r['output_tok_s']:7.2f} tok/s | TTFT {r['ttft_ms']:8.1f} ms")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', action='store_true', help='Esegue i benchmark; default: stampa piano')
    p.add_argument('--resume', type=Path, help='Riprende una sessione usando i parametri originali')
    p.add_argument('--image', default='vllm/vllm-openai:qwen38')
    p.add_argument('--model', default='Qwen/Qwen3.8-27B')
    p.add_argument('--profiles', default='baseline,single-2k,single-8k,interactive,mtp-1,mtp-2,mtp-3,kv-fp8,user-fp8-mtp')
    p.add_argument('--context', type=int, default=65536)
    p.add_argument('--gpu-memory-utilization', type=float, default=0.90)
    p.add_argument('--inputs', default='2048,16384,32768')
    p.add_argument('--output-tokens', type=int, default=512)
    p.add_argument('--requests', type=int, default=4)
    p.add_argument('--repeats', type=int, default=3)
    p.add_argument('--cache-modes', default='cold,warm')
    p.add_argument('--port', type=int, default=8000)
    p.add_argument('--startup-timeout', type=int, default=1800)
    p.add_argument('--bench-timeout', type=int, default=3600)
    p.add_argument('--hf-cache', type=Path, default=Path.home() / '.cache/huggingface')
    p.add_argument('--results', type=Path, default=ROOT / 'results')
    p.add_argument('--summarize', type=Path, help='Rigenera CSV e classifica di una directory risultati')
    args = p.parse_args()
    if args.summarize:
        summarize(args.summarize)
        return
    saved = None
    if args.resume:
        args.resume = args.resume.resolve()
        saved = json.loads((args.resume / 'plan.json').read_text())
        args.gpu_memory_utilization = saved.get('gpu_memory_utilization', 0.90)
        # Resume is deliberately immutable: never mix workload settings.
        for key in ('image', 'model', 'profiles', 'context', 'inputs', 'output_tokens',
                    'requests', 'repeats', 'cache_modes', 'port', 'startup_timeout',
                    'bench_timeout', 'hf_cache'):
            setattr(args, key, Path(saved[key]) if key == 'hf_cache' else saved[key])
    options = profiles(args.context)
    chosen = args.profiles.split(',')
    modes = args.cache_modes.split(',')
    try:
        inputs = [int(n) for n in args.inputs.split(',')]
        assert all(n > 0 for n in inputs)
        assert all(n > 0 for n in (args.output_tokens, args.requests, args.repeats,
                                   args.startup_timeout, args.bench_timeout))
        assert 1 <= args.port <= 65535
        assert 0 < args.gpu_memory_utilization < 1
        assert set(modes) <= {'cold', 'warm'}
        assert set(chosen) <= options.keys()
        assert len(set(chosen)) == len(chosen)
        assert max(inputs) + args.output_tokens + 32 <= args.context
    except (ValueError, AssertionError):
        p.error('Parametri non validi. Profili: ' + ','.join(options))
    name = 'qwen-bench-' + uuid.uuid4().hex[:12]
    base = f'http://127.0.0.1:{args.port}'

    def command(profile, image):
        model, extra = options[profile]
        base_flags = BASE.copy()
        base_flags[base_flags.index('--gpu-memory-utilization') + 1] = str(args.gpu_memory_utilization)
        return ['docker', 'run', '-d', '--name', name, '--gpus', 'all',
                '--privileged', '--ipc=host', '-p', f'127.0.0.1:{args.port}:8000',
                '-e', 'VLLM_SERVER_DEV_MODE=1',
                '-v', f'{args.hf_cache.resolve()}:/root/.cache/huggingface',
                image, model or args.model] + base_flags + extra

    count = len(chosen) * len(inputs) * len(modes) * args.repeats
    def stems():
        return [f'{length}-{mode}-r{rep + 1}' for length in inputs
                for mode in modes for rep in range(args.repeats)]
    if saved:
        completed = sum(trial_complete(args.resume / profile, stem, args.requests)
                        for profile in chosen for stem in stems())
        print(f'Ripresa: {completed}/{count} prove valide; {count - completed} da eseguire.')
    print(f'{len(chosen)} configurazioni, {count} prove, concorrenza=1; '
          f'{args.requests} richieste/prova + warmup. Contesto configurazioni ottimizzate: {args.context}.')
    for profile in chosen:
        print(profile + ': ' + shlex.join(command(profile, args.image)), flush=True)
    if not args.run:
        print('\nSolo piano. Aggiungi --run per eseguire. I profili weights-* scaricano altri pesi.')
        return

    run(['docker', 'info', '--format', '{{.ServerVersion}}'])
    image_info = json.loads(run(['docker', 'image', 'inspect', saved['image_id'] if saved else args.image]))[0]
    image_id = image_info['Id']  # Pin the image throughout this run.
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', args.port))
    out = args.resume if saved else args.results.resolve() / (dt.datetime.now().strftime('%Y%m%d-%H%M%S') + '-' + name[-6:])
    out.mkdir(parents=True, exist_ok=bool(saved))
    session_lock = (out / '.lock').open('a')
    fcntl.flock(session_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if not saved:
        write_json(out / 'plan.json', {**vars(args), 'hf_cache': str(args.hf_cache),
            'results': str(args.results), 'image_id': image_id, 'summarize': None,
            'host': os.uname().machine})
    (out / ('hardware-resume-' + name[-6:] + '.txt' if saved else 'hardware.txt')).write_text(run(['nvidia-smi'], check=False) + '\n' +
                                     Path('/proc/meminfo').read_text())
    print('Risultati: ' + str(out), flush=True)
    active = None

    def cleanup():
        nonlocal active
        if active:
            try:
                (active / 'server.log').write_text(run(['docker', 'logs', name], check=False))
                (active / 'state.json').write_text(run(['docker', 'inspect', name], check=False))
            finally:
                run(['docker', 'rm', '-f', name], check=False)
                active = None

    def interrupt(signum, frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, interrupt)
    try:
        for profile in chosen:
            folder = out / profile
            if saved and all(trial_complete(folder, stem, args.requests) for stem in stems()):
                print('Già completo: ' + profile, flush=True)
                continue
            if folder.exists():
                backup = out / 'attempts' / (profile + '-' + name[-6:])
                shutil.copytree(folder, backup)
            folder.mkdir(exist_ok=True)
            cmd = command(profile, image_id)
            (folder / 'launch.sh').write_text('#!/usr/bin/env bash\nset -euo pipefail\n' +
                                            shlex.join(cmd) + '\n')
            print('\nAvvio ' + profile, flush=True)
            active = folder
            try:
                run(cmd)
                deadline = time.monotonic() + args.startup_timeout
                while True:
                    if run(['docker', 'inspect', '-f', '{{.State.Running}}', name]).strip() != 'true':
                        raise RuntimeError('Server terminato durante avvio; vedi server.log')
                    try:
                        fetch(base, '/health')
                        break
                    except Exception:
                        if time.monotonic() >= deadline:
                            raise TimeoutError('Timeout avvio; vedi server.log')
                        time.sleep(5)
                (folder / 'models.json').write_text(fetch(base, '/v1/models'))
                reset_cache(base)  # Fail before warmup if the benchmark API is unavailable.
                (folder / 'version.txt').write_text(run(['docker', 'exec', name, 'python3', '-c',
                    'import vllm; print(vllm.__version__)']))
                # Warm kernels with a different prompt; measured cold prompts stay unseen.
                warmup = json.dumps({'model': options[profile][0] or args.model,
                    'prompt': 'Write a Python function that sorts a list and explain its complexity.',
                    'max_tokens': args.output_tokens, 'ignore_eos': True, 'temperature': 0}).encode()
                with urllib.request.urlopen(urllib.request.Request(base + '/v1/completions',
                        data=warmup, headers={'Content-Type': 'application/json'}),
                        timeout=args.bench_timeout) as response:
                    response.read()
                for length in inputs:
                    for mode in modes:
                        workload = f'{length}-{mode}'
                        for rep in range(args.repeats):
                            stem = f'{workload}-r{rep + 1}'
                            if saved and trial_complete(folder, stem, args.requests):
                                print('  Già completata: ' + stem, flush=True)
                                continue
                            meta = dict(profile=profile, workload=workload, repeat=rep + 1,
                                repeats=args.repeats, requests=args.requests, input_tokens=length,
                                output_tokens=args.output_tokens, status='running')
                            write_json(folder / (stem + '.meta.json'), meta)
                            try:
                                # Reset between trials to prevent repeated seeds hitting old cache.
                                reset_cache(base)
                                (folder / (stem + '.metrics-before.txt')).write_text(fetch(base, '/metrics'))
                                prefix = length - min(1024, length // 2) if mode == 'warm' else 0
                                bench = ['docker', 'exec', name, 'vllm', 'bench', 'serve',
                                    '--base-url', 'http://127.0.0.1:8000', '--backend', 'vllm',
                                    '--endpoint', '/v1/completions', '--model', options[profile][0] or args.model,
                                    '--dataset-name', 'random', '--random-input-len', str(length - prefix),
                                    '--random-prefix-len', str(prefix), '--random-output-len', str(args.output_tokens),
                                    '--random-range-ratio', '0', '--num-prompts', str(args.requests),
                                    '--num-warmups', '1' if mode == 'warm' else '0',
                                    '--ready-check-timeout-sec', '0',
                                    '--max-concurrency', '1', '--request-rate', 'inf',
                                    '--ignore-eos', '--seed', str(42 + rep), '--temperature', '0',
                                    '--percentile-metrics', 'ttft,tpot,itl,e2el', '--metric-percentiles', '50,95',
                                    '--save-result', '--result-dir', '/tmp', '--result-filename', stem + '.json']
                                (folder / (stem + '.command.txt')).write_text(shlex.join(bench) + '\n')
                                print(f'  {profile} {stem}', flush=True)
                                with (folder / (stem + '.log')).open('w') as log:
                                    sp.run(bench, stdout=log, stderr=sp.STDOUT,
                                           timeout=args.bench_timeout, check=True)
                                run(['docker', 'cp', name + ':/tmp/' + stem + '.json', str(folder / (stem + '.json'))])
                                (folder / (stem + '.metrics-after.txt')).write_text(fetch(base, '/metrics'))
                                meta['status'] = 'ok'
                            except (sp.TimeoutExpired, KeyboardInterrupt):
                                meta['status'] = 'interrupted'
                                raise  # Kill container: docker exec timeout alone does not stop remote work.
                            except Exception as exc:
                                meta['status'] = 'failed'
                                meta['error'] = str(exc)
                                raise  # Do not reuse a possibly unhealthy server.
                            finally:
                                write_json(folder / (stem + '.meta.json'), meta)
            except Exception as exc:
                (folder / 'error.txt').write_text(str(exc) + '\n')
                print(f'  FALLITO {profile}: {exc}', flush=True)
            finally:
                cleanup()
                summarize(out)
    finally:
        cleanup()
        summarize(out)
    print('\nRisultati: ' + str(out))


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(130)
    except (sp.SubprocessError, OSError, ValueError) as exc:
        print(f'Errore: {exc}', file=sys.stderr)
        sys.exit(1)
