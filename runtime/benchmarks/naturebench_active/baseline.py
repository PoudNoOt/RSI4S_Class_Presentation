"""MAT_05 baseline preparation and safe installation of self-contained model sources."""
import ast
from collections import defaultdict
from contextlib import closing
import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np

from benchmarks.naturebench_active.common import connect
from rsi.common import ROOT
from rsi.sandbox import assert_plain_tree


def prepare_baseline(evidence):
    """Use the same D0 holdout for the smoke check and the first live Task."""
    if not evidence.manifest['official_validation']:
        groups = defaultdict(list)
        with closing(connect(evidence.pool)) as db:
            for sid, raw in db.execute("SELECT sample_id, inputs FROM samples WHERE split='D0' AND acquired=1"):
                groups[len(json.loads(raw)['input']['constraints'])].append(sid)
        rng = np.random.RandomState(0)
        holdout = []
        for _, members in sorted(groups.items()):
            members.sort()
            rng.shuffle(members)
            holdout.extend(members[:max(1, round(.18 * len(members)))])
        evidence.select_validation(sorted(holdout), actor='task')
    with closing(connect(evidence.pool)) as db:
        counts = dict(db.execute("SELECT role, count(*) FROM samples WHERE acquired=1 GROUP BY role"))
        row = db.execute("SELECT inputs FROM samples WHERE acquired=1 AND role='train' "
                         "ORDER BY instance, ordinal LIMIT 1").fetchone()
    if row is None or not counts.get('val'):
        raise ValueError('The baseline requires acquired training and validation samples')
    # Only the public input structure goes to the model. Spectra stay in the fitting records.
    return dict(training_records=counts['train'], validation_records=counts['val'],
                example_inputs=json.loads(row['inputs']))


def example_source(stage):
    # start.sh copies the examples beside main.py. Source checkouts keep them in example/.
    path = ROOT / (stage + '.py')
    if not path.is_file():
        path = ROOT.parent / 'example' / path.name
    return path.read_text(encoding='utf-8')


def write_model(workspace, source_lines):
    """Validate the source without importing it, then atomically replace only model.py."""
    if not isinstance(source_lines, list) or not source_lines or not all(
            isinstance(line, str) and '\n' not in line and '\r' not in line for line in source_lines):
        raise ValueError('Use source_lines with one Python source line per string')
    source = '\n'.join(source_lines) + '\n'
    data = source.encode('utf-8')
    if len(data) > 150000:
        raise ValueError('model.py exceeds 150000 bytes')
    try:
        tree = ast.parse(source, filename='model.py')
        compile(tree, 'model.py', 'exec')
    except (SyntaxError, ValueError, RecursionError) as exc:
        raise ValueError(f'Invalid model.py syntax: {exc}') from exc
    functions = {node.name: node.args for node in tree.body if isinstance(node, ast.FunctionDef)}
    for name, signature in (('fit', 'fit(task, records)'), ('predict', 'predict(model, records)')):
        args = functions.get(name)
        if args is None or len(args.posonlyargs) + len(args.args) != 2 or any(
                default is None for default in args.kw_defaults):
            raise ValueError(f'Define a top-level {signature} callable with two positional arguments')

    workspace = Path(workspace)
    assert_plain_tree(workspace)
    # An inherited snapshot can have a read-only root. Only the new workspace is writable.
    workspace.chmod(0o700)
    target = workspace / 'model.py'
    tmp = tempfile.NamedTemporaryFile(dir=workspace, prefix='.model-', delete=False)
    try:
        with tmp:
            tmp.write(data)
        Path(tmp.name).replace(target)
    finally:
        Path(tmp.name).unlink(missing_ok=True)
    return dict(path='model.py', sha256=hashlib.sha256(data).hexdigest(), bytes=len(data))
