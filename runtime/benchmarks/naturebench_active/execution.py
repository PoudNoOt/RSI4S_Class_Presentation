"""Isolated fit/predict execution shared by RSI and optional diagnostics."""
import json
import os
import shutil

from rsi.common import write_json
from rsi.sandbox import assert_plain_tree
from benchmarks.naturebench_active.common import connect, digest, sha256

WORKER = '''import importlib.util,json,pickle,sys
from pathlib import Path
spec=importlib.util.spec_from_file_location('scientific_model',Path('model.py'))
module=importlib.util.module_from_spec(spec);sys.modules[spec.name]=module;spec.loader.exec_module(module)
records=[json.loads(line) for line in Path(__RECORDS__).open()]
if __MODE__ == 'fit':
    assert all(r.get('label') is not None for r in records)
    if hasattr(module, 'features') and __TASK__ == 'MAT_05':
        import numpy as np
        # Only unlabeled records are used for this diagnostic. Stay inside the fit sandbox.
        probe = [{k:v for k,v in r.items() if k != 'label'} for r in records[:8]]
        matrix = np.asarray(module.features(probe), dtype=float)
        if matrix.ndim != 2 or matrix.shape[0] != len(probe) or not matrix.shape[1] or not np.isfinite(matrix).all():
            raise ValueError('Expected a finite, nonempty feature matrix with one row per record')
        print('MAT05_FEATURE_WIDTH', matrix.shape[1], flush=True)
    model=module.fit(__TASK__,records)
    if __TASK__ == 'MAT_05':
        import math
        probes=[json.loads(line) for line in Path(__PROBES__).open()]
        assert all('label' not in r for r in probes)
        try:
            predictions=module.predict(model,probes)
            assert len(predictions)==len(probes), 'Prediction length mismatch'
            for value in predictions:
                assert set(value)=={'target'}, 'Output must contain target only'
                assert math.isfinite(float(value['target'])), 'Target must be finite'
        except Exception as exc:
            raise ValueError('Public-schema prediction check failed for 1–5 regions (core + 0–4 shells); keep feature width fixed and handle the fifth region: '+str(exc)) from exc
        print(json.dumps(dict(public_schema_probe=True,regions=[1,2,3,4,5],test_inputs_read=False,test_truth_read=False)))
    with Path('model.pkl').open('wb') as f:pickle.dump(model,f)
else:
    assert all('label' not in r for r in records)
    with Path('model.pkl').open('rb') as f:model=pickle.load(f)
    result=module.predict(model,records)
    assert len(result)==len(records), 'Prediction length mismatch'
    with Path('output/predictions.jsonl').open('w') as f:
        for row,value in zip(records,result):
            f.write(json.dumps(dict(sample_id=row['sample_id'],prediction=value),allow_nan=False)+'\\n')
print(json.dumps(dict(mode=__MODE__,records=len(records))))
'''


def development_rows(evidence, role, *, deadline=None):
    # Only the curated public DB is read here. Q stays hidden, including Q in
    # an internal validation group; no label is acquired for evaluation.
    from .preparation import database, check
    records = []
    with database(evidence.pool, deadline) as db:
        for row in db.execute('SELECT sample_id,instance,group_id,inputs,label FROM samples WHERE acquired=1 AND role=? ORDER BY instance,ordinal', (role,)):
            check(deadline)
            r = dict(row)
            r['inputs'] = json.loads(r['inputs']); r['label'] = json.loads(r['label'])
            records.append(r)
    check(deadline)
    return records


def scientific_worker(python, task, mode, problem, workspace, logs, seconds, resource_limits=None, *, gpu):
    """Confine scientific code; only frozen prediction may omit its deadline."""
    from rsi.sandbox import Sandbox
    if mode not in ('fit','predict') or task != 'MAT_05':
        raise ValueError('Unknown scientific worker mode')
    if seconds is None and mode != 'predict':
        raise ValueError('Only frozen prediction may run without a time limit')
    if seconds is not None and seconds <= 0:
        raise TimeoutError('Original research deadline has expired')
    if mode == 'fit' and task == 'MAT_05':
        from benchmarks.naturebench_active.adapters.nanoparticle import schema_probes
        from benchmarks.naturebench_active.common import jsonl
        jsonl(problem / 'schema_probes.jsonl', schema_probes())
    logs = logs / ('attempt-%03d' % (len(list(logs.glob('attempt-*'))) + 1))
    allowed = sorted(os.sched_getaffinity(0))
    limits = dict(resource_limits or {})
    cpus = sorted(limits.get('cpu_affinity') or allowed)
    if not set(cpus) <= set(allowed):
        raise ValueError('Assigned CPUs outside host affinity')
    threads = limits.get('threads', len(cpus))
    if type(threads) is not int or not 1 <= threads <= len(cpus):
        raise ValueError('Worker threads must fit the assigned CPU allocation')
    # Library thread pools also consume RLIMIT_NPROC; match local Sandbox headroom.
    limits.update(threads=threads,
                  max_processes=min(512, limits.get('max_processes', 512)), cpu_affinity=cpus)
    code = WORKER.replace('__RECORDS__', repr(str(problem / 'records.jsonl')))
    code = code.replace('__PROBES__', repr(str(problem / 'schema_probes.jsonl')))
    code = code.replace('__MODE__', repr(mode)).replace('__TASK__', repr(task))
    sandbox = Sandbox(python, problem, workspace, logs, gpu=gpu,
                      limits=limits, frozen_workspace=mode != 'fit')
    result = sandbox.run(code, seconds)
    result.update(mode=mode, gpu=gpu, gpu_uuid=sandbox.gpu_uuid)
    write_json(logs / 'result.json', result)
    if result['returncode']:
        # Replay logs are private to the host. Return enough of this worker's
        # own diagnostics for Task/Meta repair without opening that directory.
        # Put the authoritative termination reason before the output: a warning
        # in a timed-out process is not evidence that the warning caused a crash.
        failure = dict(mode=mode, returncode=result['returncode'],
                       reason=result.get('reason') or 'process_exit',
                       seconds=result['seconds'], time_limit_seconds=seconds)
        output = result.get('stdout', '').encode()
        clipped = len(output) > 2400
        tail = output[-2400:].decode(errors='replace').strip()
        message = 'Scientific worker failed: ' + json.dumps(failure)
        if tail:
            message += '\nWorker output tail' + (' (truncated)' if clipped else '') + ':\n' + tail
        message += '\nOrganizer log: ' + result['log']
        raise RuntimeError(message)
    assert_plain_tree(workspace)
    return result
