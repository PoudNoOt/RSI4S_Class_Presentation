"""Execute environment prerequisites before the research clock and model calls."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from benchmarks.naturebench_active.common import sha256
from benchmarks.naturebench_active.scoring.process import NativeProcesses
from rsi.common import ROOT, write_json
from rsi.sandbox import Sandbox


def check_bubblewrap(directory, gpu, cpus):
    """Check the real launcher with private data beside the allowed inputs."""
    root = Path(directory) / 'bubblewrap'
    inputs = root / 'inputs'
    inputs.mkdir(parents=True)
    (inputs / 'readable').write_text('public')
    (root / 'private').write_text('host-only')
    sandbox = Sandbox(sys.executable, inputs, root / 'workspace', root / 'logs', gpu,
                      limits={'cpu_affinity': cpus, 'threads': 1})
    code = """
import json, os, socket
from pathlib import Path
data = Path(os.environ['PROBLEM_DIR'])
assert (data / 'readable').read_text() == 'public'
assert not (data.parent / 'private').exists()
assert os.getpid() == 1
assert not os.environ.get('DEEPSEEK_API_KEY')
assert os.environ['CUDA_VISIBLE_DEVICES'] or not list(Path('/dev').glob('nvidia*'))
try:
    (data / 'readable').write_text('forbidden')
except OSError:
    pass
else:
    raise RuntimeError('Input mount is writable')
try:
    socket.socket(socket.AF_INET, socket.SOCK_STREAM)
except PermissionError:
    pass
else:
    raise RuntimeError('Internet socket was allowed')
Path('probe').write_text('ok')
print(json.dumps({name: os.readlink('/proc/self/ns/' + name)
                  for name in ('user', 'mnt', 'pid', 'net', 'ipc', 'uts')}))
"""
    result = sandbox.run(code, 30)
    if result['returncode'] or result['reason'] or not (sandbox.workspace / 'probe').is_file():
        raise RuntimeError('Bubblewrap preflight failed: ' + result['stdout'][-1600:])
    namespaces = json.loads(result['stdout'].splitlines()[-1])
    if any(os.readlink('/proc/self/ns/' + name) == value for name, value in namespaces.items()):
        raise RuntimeError('Bubblewrap did not isolate all required namespaces')
    return dict(backend=result['confinement'], namespaces=namespaces, gpu_uuid=sandbox.gpu_uuid)


def worker(task, source, directory, gpu, cpus):
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    os.sched_setaffinity(0,cpus)
    checks={}
    def check(name, function):
        started=time.monotonic()
        try:checks[name]=dict(success=True,details=function(),seconds=time.monotonic()-started)
        except Exception as exc:checks[name]=dict(success=False,error=f'{type(exc).__name__}: {exc}',seconds=time.monotonic()-started)
        write_json(directory/'environment.json',dict(task=task,python=sys.executable,gpu=gpu,cpu_affinity=cpus,
                                                    checks=checks,success=all(c['success'] for c in checks.values())))
    def cuda():
        import torch
        if gpu is None or not torch.cuda.is_available() or torch.cuda.device_count()!=1:
            raise RuntimeError('Exactly one assigned CUDA device must be available to scientific workers')
        x=torch.tensor([2.],device='cuda',requires_grad=True);loss=(x*x).sum();loss.backward()
        assert x.grad.item()==4.
        uuid=subprocess.check_output(['nvidia-smi','-i',str(gpu),'--query-gpu=uuid','--format=csv,noheader'],text=True,timeout=10).strip()
        return dict(torch=torch.__version__,cuda=torch.version.cuda,visible=os.environ['CUDA_VISIBLE_DEVICES'],
                    gpu_uuid=uuid,gradient=4.)
    check('bubblewrap', lambda: check_bubblewrap(directory, gpu, cpus))
    if gpu is None:
        if task != 'MAT_05':
            raise ValueError('CPU preflight is limited to MAT_05')
        def sklearn_cpu():
            import numpy as np
            import sklearn
            from sklearn.linear_model import LinearRegression
            model=LinearRegression().fit([[0.],[1.],[2.]], [1.,3.,5.])
            prediction=float(model.predict([[3.]])[0])
            if not np.isclose(prediction,7.):
                raise RuntimeError('Unexpected scikit-learn CPU prediction')
            return dict(sklearn=sklearn.__version__,numpy=np.__version__,prediction=prediction,device='cpu')
        check('sklearn_cpu_execution',sklearn_cpu)
    else:
        check('cuda_execution',cuda)
    return json.loads((directory/'environment.json').read_text())


def check_environment(task, source, directory, *, python=sys.executable,gpu,resources,seconds=180):
    directory=Path(directory).resolve();directory.mkdir(parents=True,exist_ok=False)
    cpus=resources['cpu_affinity'];threads=resources.get('threads',len(cpus))
    environment=dict(os.environ,CUDA_VISIBLE_DEVICES='' if gpu is None else str(gpu),DGLBACKEND='pytorch',
                     PATH=str(Path(python).parent)+os.pathsep+os.environ.get('PATH',''),
                     OMP_NUM_THREADS=str(threads),MKL_NUM_THREADS=str(threads),OPENBLAS_NUM_THREADS=str(threads))
    command=[python,'-m','benchmarks.naturebench_active.preflight','--worker','--task',task,
             '--source',str(source),'--directory',str(directory),'--cpus',','.join(map(str,cpus))]
    command.extend(['--cpu-only'] if gpu is None else ['--gpu',str(gpu)])
    started=time.monotonic()
    source_hash=sha256(Path(__file__))
    try:
        with (directory/'worker.log').open('w') as log,NativeProcesses().managed() as processes:
            processes.run(command,stdout=log,stderr=subprocess.STDOUT,cwd=ROOT,env=environment,timeout=seconds)
        result=json.loads((directory/'environment.json').read_text())
        if not result['success']:raise RuntimeError('Environment prerequisites failed: '+str(result['checks']))
        if sha256(Path(__file__))!=source_hash:raise RuntimeError('Preflight source changed during execution')
        result.update(preflight_seconds=time.monotonic()-started,preflight_source_sha256=sha256(Path(__file__)),
                      research_clock_started=False,test_truth_read=False)
        write_json(directory/'environment.json',result)
        return result
    except BaseException as exc:
        report=directory/'environment.json'
        checks=json.loads(report.read_text()).get('checks',{}) if report.exists() else {}
        failed={name:row.get('error') for name,row in checks.items() if not row.get('success')}
        tail=(directory/'worker.log').read_text(errors='replace')[-2400:]
        write_json(directory/'failure.json',dict(error=f'{type(exc).__name__}: {exc}',seconds=time.monotonic()-started,
            checks=str(report),failed_checks=failed,log_tail=tail))
        if not isinstance(exc,Exception):raise
        raise RuntimeError('Environment preflight failed before research: '+
                           (json.dumps(failed) if failed else tail or str(exc))) from exc


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--worker',action='store_true',required=True)
    for name in ('task','source','directory'):p.add_argument('--'+name,required=True)
    device=p.add_mutually_exclusive_group(required=True)
    device.add_argument('--gpu',type=int);device.add_argument('--cpu-only',action='store_true')
    p.add_argument('--cpus',required=True)
    a=p.parse_args();result=worker(a.task,a.source,a.directory,a.gpu,list(map(int,a.cpus.split(','))))
    sys.exit(0 if result['success'] else 1)
