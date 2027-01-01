"""One private, local Qwen worker shared by all roles in a single run."""
import json
import os
from pathlib import Path
import subprocess
import time

from .api import (APIContextExceeded, APIOutputTruncated, APIRequestError, BudgetExceeded,
                  bounded_agent_response, request_deadline)
from .common import encoded, write_json
from .context import measure_messages

MODEL = 'Qwen/Qwen3-8B'
WEIGHTS = Path('/data1/users/sxp/sxp/modal/Qwen3-8B')
PYTHON = Path('/data1/users/sxp/.conda/envs/modal/bin/python')
MAX_OUTPUT = 4096


class LocalQwenMemoryError(APIRequestError):
    """The worker survived an allocation failure and can accept a shorter request."""


def select_gpu(requested, science_gpu):
    def query(kind, fields):
        text = subprocess.check_output(['nvidia-smi', f'--query-{kind}={fields}',
                                        '--format=csv,noheader,nounits'], text=True, timeout=15)
        return [line.split(', ') for line in text.splitlines() if line.strip()]

    busy = {row[0] for row in query('compute-apps', 'gpu_uuid')}
    for index, uuid, used, util in query('gpu', 'index,uuid,memory.used,utilization.gpu'):
        if int(index) == science_gpu or (requested is not None and int(index) != requested):
            continue
        if uuid not in busy and int(used) <= 1024 and int(util) == 0:
            return int(index), uuid
    raise RuntimeError('No idle Qwen GPU available outside the science allocation')


class LocalQwen:
    def __init__(self, directory, gpu=None, science_gpu=None):
        self.directory = Path(directory)
        self.index, self.uuid = select_gpu(gpu, science_gpu)
        self.process = None
        self.restarted = False

    def __enter__(self):
        return self._start(300)

    def _start(self, timeout):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=self.uuid, HF_HUB_OFFLINE='1',
                   TRANSFORMERS_OFFLINE='1', PYTHONNOUSERSITE='1', PYTHONPATH='',
                   # A full tokenizer pool can exhaust the per-account process
                   # allowance inherited by Bubblewrap on many-core hosts.
                   TOKENIZERS_PARALLELISM='false', RAYON_NUM_THREADS='1')
        self.process = subprocess.Popen(
            [str(PYTHON), '-B', '-u', str(Path(__file__).with_name('qwen_worker.py')), str(WEIGHTS)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, encoding='utf-8', env=env)
        try:
            with request_deadline(timeout):
                self.info = self._receive()
            if self.info['model'] != MODEL or self.info['dtype'] != 'bfloat16':
                raise RuntimeError('Unexpected inference backend')
            return self
        except BaseException:
            self.close()
            raise

    def __exit__(self, *exc):
        self.close()

    def ensure_running(self, remaining):
        """A timed-out request closes the worker. Restart once without resetting the run ledger."""
        if self.process is not None and self.process.poll() is None:
            return
        self.close()
        if self.restarted:
            raise APIRequestError('Local Qwen worker stopped after its single restart')
        if remaining <= 0:
            raise BudgetExceeded('No time remains to restart the local Qwen worker')
        self.restarted = True
        previous = self.info
        self._start(min(remaining, 300))
        keys = ('model', 'revision', 'dtype', 'context_window', 'rope_scaling', 'gpu')
        if any(previous.get(key) != self.info.get(key) for key in keys):
            self.close()
            raise APIRequestError('Local Qwen configuration changed during restart')
        self.journal.add('local_qwen_restarted', gpu_index=self.index, revision=self.info['revision'])

    def close(self):
        if self.process is None:
            return
        try:
            self.process.stdin.close()
        except BrokenPipeError:
            pass
        try:
            self.process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()
        self.process.stdout.close()
        self.process = None

    def _receive(self):
        line = self.process.stdout.readline()
        if not line:
            raise APIRequestError('Local Qwen worker exited unexpectedly', retryable=True)
        return json.loads(line)

    def bind(self, budget, journal):
        self.budget, self.journal = budget, journal
        info = dict(self.info, gpu_index=self.index, gpu_uuid=self.uuid, max_output_tokens=MAX_OUTPUT,
                    thinking=False, do_sample=False, weights=str(WEIGHTS))
        write_json(self.directory / 'model_limits.json', info)
        journal.add('model_limits_resolved', **info)
        return self

    def complete(self, messages, role, version, remaining, *, purpose=None):
        if purpose not in (None, 'complete_task_history') or (purpose and role != 'meta'):
            raise ValueError('Invalid complete-history request')
        if remaining is None or remaining <= 0:
            raise BudgetExceeded('Solve time exhausted before local inference')
        if self.process is None or self.process.poll() is not None:
            raise APIRequestError('Local Qwen worker is unavailable for this request', retryable=True)
        request = dict(model=MODEL, messages=messages, max_tokens=MAX_OUTPUT, stream=False,
                       temperature=0, enable_thinking=False)
        reserved = self.budget.reserve(messages, MAX_OUTPUT)
        call = self.budget.calls
        prefix = self.directory / f'{call:04d}'
        usage = None
        started = time.monotonic()
        try:
            write_json(prefix.with_suffix('.request.json'), request)
            self.journal.add('api_start', call=call, role=role, version=version, model=MODEL,
                             **measure_messages(messages))
            with request_deadline(min(remaining, 600)):
                self.process.stdin.write(encoded(request) + '\n')
                self.process.stdin.flush()
                reply = self._receive()
            write_json(prefix.with_suffix('.response.json'), reply)
            if reply.get('error') == 'cuda_out_of_memory':
                usage = dict(prompt_tokens=reply['prompt_tokens'], completion_tokens=0)
                self.journal.add('local_qwen_oom', call=call, role=role, version=version, **reply)
                raise LocalQwenMemoryError('Local Qwen CUDA out of memory during generation', retryable=True)
            if reply.get('error') == 'context_length_exceeded':
                usage = dict(prompt_tokens=reply['prompt_tokens'], completion_tokens=0)
                raise APIContextExceeded('Input exceeds the local Qwen context window')
            usage = reply['usage']
            choice = reply['choices'][0]
            content = choice['message']['content']
            reason = choice['finish_reason']
            self.journal.add('api_end', call=call, role=role, version=version,
                             seconds=time.monotonic()-started, response_transport='local', finish_reason=reason)
            if purpose and reason == 'length':
                raise APIOutputTruncated('Complete-history notes exceeded the local Qwen output limit')
            if not content.strip():
                raise APIRequestError('Local Qwen returned empty content')
            if not purpose and role in ('task', 'meta', 'data'):
                return bounded_agent_response(content, reason)
            return content
        except (TimeoutError, OSError, ValueError) as exc:
            self.close()
            raise APIRequestError(f'Local Qwen inference failed: {exc}', retryable=isinstance(exc, BrokenPipeError)) from exc
        finally:
            self.budget.settle(reserved, usage)
