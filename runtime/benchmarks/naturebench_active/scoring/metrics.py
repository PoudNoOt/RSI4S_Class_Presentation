"""Host-side validation adapters. Never open an independent Test truth file."""
import ast
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn import metrics as skmetrics

SUPPORTED={'MAT_05'}

def native_functions(source, names, constants=()):
    tree = ast.parse(source.read_bytes())
    selected = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    if {n.name for n in selected} != set(names):
        raise ValueError('Missing native metric function')
    namespace = dict(np=np, pd=pd, pearsonr=pearsonr, spearmanr=spearmanr, ValidationError=ValueError)
    for name in ('roc_auc_score', 'average_precision_score', 'accuracy_score', 'precision_score',
                 'recall_score', 'f1_score', 'matthews_corrcoef', 'mean_squared_error', 'mean_absolute_error', 'r2_score'):
        namespace[name] = getattr(skmetrics, name)
    for n in tree.body:
        if isinstance(n, ast.Assign):
            for target in n.targets:
                if isinstance(target, ast.Name) and target.id in constants:
                    namespace[target.id] = ast.literal_eval(n.value)
    exec(compile(ast.Module(body=selected, type_ignores=[]), str(source), 'exec'), namespace)
    return namespace

def aligned_predictions(records, predictions):
    expected = [r['sample_id'] for r in records]
    actual = [r['sample_id'] for r in predictions]
    if len(set(expected)) != len(expected) or len(set(actual)) != len(actual):
        raise ValueError('Duplicate sample IDs in scoring input')
    if set(actual) != set(expected):
        raise ValueError('Predictions must cover every validation sample exactly once')
    by_id = {r['sample_id']: r['prediction'] for r in predictions}
    return [by_id[sid] for sid in expected]


def score(task, records, predictions, source_root, training_records=None):
    if task not in SUPPORTED:
        raise NotImplementedError('Native validation metric adapter pending: ' + task)
    values = aligned_predictions(records, predictions)
    source = Path(source_root) / task / 'evaluation/evaluator.py'
    source_bytes = source.read_bytes()
    result=scientific_score(task,records,values,source)
    result.update(native_metric_source=str(source),native_metric_sha256=hashlib.sha256(source_bytes).hexdigest(),test_truth_read=False)
    return result

def scalar(value):
    a=np.asarray(value,dtype=float)
    if a.size!=1 or not np.isfinite(a).all():raise ValueError('Expected one finite scalar prediction')
    return float(a.reshape(-1)[0])


def scientific_score(task,records,values,source):
    names=['_compute_split_mse']
    native=native_functions(source,names)
    instances={}
    for instance in sorted({r['instance'] for r in records}):
        pairs=[(r,p) for r,p in zip(records,values) if r['instance']==instance]
        if task=='MAT_05':
            truth={};pred=[]
            for r,p in pairs:
                if set(p)!={'target'}:raise ValueError('Nanoparticle prediction requires target only')
                x=np.asarray(r['label']['wavelength_spectrum_x'],float);y=np.asarray(r['label']['wavelength_spectrum_y'],float)
                truth[r['sample_id']]=float(np.log10(100+y[(np.abs(x)>300)&(np.abs(x)<450)].sum()))
                pred.append(dict(_id=r['sample_id'],target=scalar(p['target'])))
            metrics={'MSE_x1000':native['_compute_split_mse'](pd.DataFrame(pred),truth)}
        instances[instance]=dict(count=len(pairs),metrics=metrics)
        if task=='MAT_05':
            instances[instance]['coverage_note']='Internal D0 holdout; independent IID/OOD Test metrics not computed'
    return dict(instances=instances,native_metric_functions=names)
