"""MAT_05 Starter Kit"""
import argparse
import getpass
import json
import os
import random
from pathlib import Path
import sys
from datetime import datetime
import urllib.request

from rsi.common import ROOT, write_json
from rsi.harness import run_task
from rsi.local_qwen import LocalQwen, MODEL, MAX_OUTPUT
from rsi.sandbox import bubblewrap_path, validate_resources
from benchmarks.naturebench_active.release import freeze
import numpy as np
from collections import defaultdict

from benchmarks.naturebench_active.common import connect
from benchmarks.naturebench_active.release import protocol_settings
from benchmarks.naturebench_active.runtime import ActiveEvaluation
from rsi.evaluation import valid_score
from rsi.freeze import code_hashes
from rsi.schedule import MAX_ROUNDS


def smoke(config, directory, both=False):
    directory = Path(directory).resolve()
    task = "MAT_05"
    hashes = code_hashes()
    settings = protocol_settings(config)
    evaluation = ActiveEvaluation(
        task, Path(config["data_root"]) / task, directory, seconds=300, gpu=config["gpu"],
        wall_seconds=300, resource_limits=config.get("sandbox_resources"),
        source_root=config["naturebench_source_root"],
        validation_policy=settings["internal_validation"],
        evaluation_phases=settings["evaluation_phases"],
    )
    evaluation.start()
    try:
        with connect(evaluation.evidence.pool) as db:
            groups = defaultdict(list)
            for sid, inputs in db.execute("SELECT sample_id, inputs FROM samples WHERE split='D0' AND acquired=1"):
                groups[len(json.loads(inputs)["input"]["constraints"])].append(sid)
        # T00's original split, stratified by the number of regions.
        rng = np.random.RandomState(0)
        holdout = []
        for _, members in sorted(groups.items()):
            members.sort()
            rng.shuffle(members)
            holdout.extend(members[:max(1, round(.18 * len(members)))])
        holdout.sort()
        evaluation.evidence.select_validation(holdout, actor="task")

        def validate(stage, expected_fit):
            workspace = directory / stage / "workspace"
            workspace.mkdir(parents=True)
            (workspace / "model.py").write_bytes(Path(__file__).with_name(stage + ".py").read_bytes())
            result = evaluation.evaluate(workspace.parent)
            audit = result["training_audit"]
            for worker in (audit["execution"], result["inference_verification"]["execution"]):
                if worker["gpu"] != config["gpu"] or bool(worker["gpu_uuid"]) != (config["gpu"] is not None) or worker["returncode"] or worker["reason"]:
                    raise RuntimeError("Expected successful fit and prediction")
            if (not valid_score(result, evaluation.state.primary_table) or result["test_truth_read"]
                    or audit["fitting_records"] != expected_fit
                    or audit["validation_records"] != 100 or audit["sample_id_overlap"] or audit["group_id_overlap"]):
                raise RuntimeError("Invalid MAT_05 D0 validation result")
            score = result["raw_scores"]["sunset_1"]["MSE_x1000"]
            print(f"{stage} | fit {expected_fit} | validation 100 | MSE x1000 = {score:.6f} | shared samples {audit['sample_id_overlap']} | shared groups {audit['group_id_overlap']}", flush=True)
            return score

        pool = evaluation.pool_audit
        print(f"D0/Q | shared samples {pool['sample_id_overlap']} | shared groups {pool['group_id_overlap']}")
        scores = {"T00": validate("T00", 457)}
        if both:
            # Replay M00's acquisition on a separate example ledger. No sample IDs are shipped.
            buckets = defaultdict(list)
            with connect(evaluation.evidence.pool) as db:
                for sid, raw in db.execute("SELECT sample_id, inputs FROM samples WHERE split='Q' AND acquired=0"):
                    fields = json.loads(raw)["input"]
                    elements = tuple(sorted({row[2] for row in fields["dopant_specifications"] if len(row) > 2}))
                    buckets[len(fields["constraints"]), elements].append(sid)
            sampler = random.Random(0)
            picked = []
            for ids in buckets.values():
                sampler.shuffle(ids)
                picked.extend(ids[:max(2, round(.16 * len(ids)))])
            evaluation.evidence.query(picked, actor="meta", reason="Reproduce M00 stratified acquisition")
            print(f"M00 | acquired {len(picked)} labels", flush=True)
            scores["T01"] = validate("T01", 1265)
        return dict(success=True, code_hashes=hashes, protocol_settings=settings, task=task,
                    gpu=config["gpu"], test_truth_read=False, scores=scores)
    finally:
        evaluation.close()



def balance(key):
    req = urllib.request.Request('https://api.deepseek.com/user/balance',
                                 headers={'Authorization': 'Bearer ' + key})
    with urllib.request.urlopen(req, timeout=30) as response:
        for row in json.load(response)['balance_infos']:
            print('DeepSeek balance:', row['currency'], row['total_balance'])


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument('--bundle', type=Path, required=True)
    p.add_argument('--seconds', type=int, help='Shared research budget (default: 900 seconds per requested round)')
    p.add_argument('--check', action='store_true')
    p.add_argument('--gpu', type=int, help='Optional GPU for scientific evaluation')
    p.add_argument('--llm-gpu', type=int, help='Local model GPU index (default: choose an idle GPU)')
    p.add_argument('--model', choices=[MODEL, 'deepseek-flash'], default=MODEL)
    p.add_argument('--rounds', type=int, default=MAX_ROUNDS, help='Task stages including T00 (default: 40)')
    p.add_argument('--mode', choices=['fixed','coevolve'], default='fixed')
    p.add_argument('--memory-mode', choices=['off', 'run', 'both'], default='both')
    p.add_argument('--memory-root', type=Path, default=Path.home() / '.local/share/mat05-starter/memory')
    p.add_argument('--no-publish', action='store_true', help='Read the shared snapshot without publishing results')
    p.add_argument('--memory-snapshot', type=int, help='Use a specific shared version for evaluation (implies --no-publish)')
    a = p.parse_args(argv)
    if not 1 <= a.rounds <= MAX_ROUNDS or (a.gpu is not None and a.gpu < 0):
        p.error('Use 1 to 40 rounds and a nonnegative device index.')
    if a.llm_gpu is not None and (a.model != MODEL or a.llm_gpu < 0 or a.llm_gpu == a.gpu):
        p.error('Use a separate nonnegative --llm-gpu index for local Qwen.')
    if a.seconds is None:
        a.seconds = 900 * a.rounds
    if a.seconds < 1:
        p.error('Use a positive shared research budget.')
    if a.memory_snapshot is not None:
        if a.memory_snapshot < 0 or a.memory_mode != 'both':
            p.error('--memory-snapshot requires a nonnegative version and --memory-mode both')
        a.no_publish = True
    return a


def main():
    a = parse_args()
    if sys.platform != 'linux':
        raise SystemExit('MAT_05 requires Linux with Bubblewrap and user namespaces.')
    bubblewrap_path()
    run_id = datetime.now().strftime('mat05-%Y%m%d-%H%M%S-%f')
    checks = ROOT / 'provenance' / run_id
    work = checks / 'offline'
    work.mkdir(parents=True)
    data = a.bundle.resolve()
    cfg = dict(naturebench_active=True, model=a.model, reuse_artifacts=True,
               budget=dict(api_calls=None, api_tokens=None), api_request_timeout_seconds=600,
               api_max_retries=3, task_calls=None, meta_calls=None, max_output_tokens=MAX_OUTPUT if a.model == MODEL else 'model_max',
               tasks=['MAT_05'], rounds=a.rounds, mode=a.mode, gpu=a.gpu,
               memory_mode=a.memory_mode, memory_root=str(a.memory_root.resolve()),
               memory_snapshot=a.memory_snapshot, publish_memory=not a.no_publish,
               cpu_only=a.gpu is None, validation_only=True,
               python=sys.executable, credentials=None,
               sandbox_resources=validate_resources(dict(cpu_affinity=sorted(os.sched_getaffinity(0))[:2],
                                                          threads=1, memory_limit_bytes=4*1024**3)),
               data_root=str(data/'packages'), naturebench_source_root=str(data/'sources'),
               freeze_manifest=str(checks/'freeze.json'), meta_selection_seconds=None,
               experiment_scope='MAT_05 development validation and read-only Meta selection.')
    cfg['budget'].update(solve_seconds=a.seconds, wall_seconds=a.seconds)
    report = smoke(cfg, work, both=a.check)
    write_json(checks/'smoke.json', report)
    freeze(cfg, checks/'smoke.json', checks/'freeze.json', cfg['tasks'])
    if a.check:
        from benchmarks.naturebench_active.preflight import check_environment
        check_environment('MAT_05', cfg['naturebench_source_root'], checks/'preflight',
                          python=sys.executable, gpu=a.gpu, resources=cfg['sandbox_resources'])
        print('Passed | no API calls')
        return
    folder = ROOT/'runs'/run_id
    print(f'Task rounds: {a.rounds} | shared budget: {a.seconds}s | memory: {a.memory_mode}')
    print('Run:', folder, flush=True)
    if a.model == MODEL:
        with LocalQwen(folder/'calls', a.llm_gpu, a.gpu) as worker:
            cfg['local_inference'] = dict(worker.info, gpu_index=worker.index, gpu_uuid=worker.uuid)
            result = run_task(cfg, 'MAT_05', folder, client_factory=worker.bind)
    else:
        result = run_deepseek(cfg, folder)
    for row in result.get('task_rounds', []):
        print(row['run_id'], 'PASS' if row['passed'] else 'INCOMPLETE',
              ', '.join(row['valid_artifacts']) or str(row.get('error'))[:200])
    decision = result.get('meta_selection', {}).get('decision') or {}
    print('Status:', result['status'], 'Validated rounds:',
          f"{result.get('completed_task_runs', 0)}/{a.rounds}", 'Selection:', decision.get('artifact'))
    if (result['status'] != 'completed' or not result.get('all_rounds_valid')
            or not result.get('selection_valid') or result.get('completed_task_runs') != a.rounds):
        raise SystemExit(result.get('error') or 'Incomplete run. See summary.json and session records.')


def run_deepseek(cfg, folder):
    if not sys.stdin.isatty():
        raise SystemExit('Please run from an interactive terminal.')
    key = getpass.getpass('DeepSeek key: ').strip()
    if not key or any(c.isspace() for c in key):
        raise SystemExit('Missing DeepSeek credential')
    # The original APIClient accepts a file path. Use a root-only anonymous RAM file.
    fd = os.memfd_create('rsi-credential', os.MFD_CLOEXEC)
    try:
        os.fchmod(fd, 0o600)
        os.write(fd, json.dumps(dict(api_key=key, base_url='https://api.deepseek.com')).encode())
        cfg['credentials'] = f'/proc/self/fd/{fd}'
        return run_task(cfg, 'MAT_05', folder)
    finally:
        os.close(fd)
        try:
            balance(key)
        except (OSError, ValueError, KeyError):
            print('DeepSeek balance unavailable.', file=sys.stderr)


if __name__ == '__main__':
    main()
