"""Confinement and host capability bridge for executable M/T source bundles."""
from __future__ import annotations

import json
import itertools
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path

from rsi.data_agent import INSPECT, model_interface, read_section, DATA_EDITS, DATA_OPS, TASK_EDITS, assemble, check_edits, route, versions
from benchmarks.naturebench_active.data_analysis import profile, select_batch
from rsi.api import BudgetExceeded, APIOutputTruncated, APIRequestError, APIContextExceeded
from rsi.agent_sources import source_revision
from rsi.chain import DISTILLATION_SECONDS, check_bundle, distillation_timing, render_experience, sha256_text
from rsi.context import PromptContext, ToolResults, compact_budget
from rsi.context_policy import AGENT_TRANSPORT_BYTES, load_policy
from rsi.common import encoded, write_json
from rsi.host_io import HostIODeadline, run_io
from rsi.history import OPS as META_HISTORY, publish as publish_history
from rsi.evaluation import valid_score
from rsi.local_qwen import LocalQwenMemoryError
from rsi.research import evaluation_card, parents, planning_context, validate_plan, intent, new_evidence
from rsi.recovery import StageFailures, apply_repair_limit, check_new_strategy, failure_report, fallback_plan
from rsi.development import Development, bash, reusable_parent
from rsi.sandbox import Sandbox, assert_plain_tree
from rsi.schedule import (META_STAGE_CALLS, META_STAGE_SECONDS, TASK_STAGE_CALLS, TASK_STAGE_SECONDS,
                          stage_timing, research_budget, meta_selection_seconds)
from rsi.store import hashes, read_text, safe_path, seal
from rsi.strategy import execution_evidence, model_edit_error
from benchmarks.evidence import TASK_OPS as TASK_EVIDENCE_OPS, META_OPS as META_EVIDENCE_OPS, OPS as ALL_EVIDENCE_OPS

HISTORY = {'list_history', 'read_record', 'read_version', 'read_artifact'}
TASK_OPS = HISTORY | TASK_EVIDENCE_OPS | {'read_model', 'write_model', 'finish', 'llm', 'read_tool_result', 'get_time'}
META_OPS = HISTORY | META_HISTORY | META_EVIDENCE_OPS | {'bash', 'editor', 'create_candidate', 'read_file', 'write_file', 'check_candidate', 'submit_candidate', 'finish', 'llm', 'read_tool_result', 'get_time'}
MEMORY_OPS = {'write_run_memory', 'plan_next'}
FINAL_SELECTION_OPS = HISTORY | META_HISTORY | {'llm', 'read_tool_result', 'finish', 'get_time',
                                 'select_final_artifact', 'finish_experiment'}
DISTILLATION_OPS = HISTORY | META_HISTORY | {'bash', 'editor', 'llm', 'read_tool_result', 'finish', 'get_time'}


class StageDeadlineReached(RuntimeError):
    pass


class AgentTransportExceeded(RuntimeError):
    pass


class AgentProcessFailed(RuntimeError):
    """The confined Agent step crashed; nothing it produced is published."""


class ProcessAgent:
    """Reload a complete source bundle in a new confined process for every step.

    The Agent owns its resumable state and control flow, but never host credentials
    or the capability dispatcher. No generated code is imported into the host.
    """
    def __init__(self, config, source, directory, gpu, journal, identity, remaining, attribution=None,
                 mutable_source=False):
        self.source, self.directory = Path(source), Path(directory)
        self.mutable_source = mutable_source
        self.directory.mkdir(parents=True, exist_ok=True)
        public = self.directory / 'public_interface'
        public.mkdir(exist_ok=True)
        self.sandbox = Sandbox(config['python'], public, self.directory / 'scratch',
                               self.directory / 'processes', gpu,
                               read_extra=[] if mutable_source else [self.source],
                               write_extra=[self.source] if mutable_source else [],
                               limits=config.get('sandbox_resources'))
        self.journal, self.identity, self.remaining = journal, identity, remaining
        self.attribution = attribution or {}
        self.expected = hashes(self.source)
        self.source_revisions = set()
        self.index = 0

    def step(self, state, context, response):
        files = hashes(self.source)
        if not self.mutable_source and files != self.expected:
            raise RuntimeError('Agent source changed during execution')
        if self.remaining() <= 0:
            raise BudgetExceeded('Agent step has no allotted time left')
        revision = source_revision(files) if self.mutable_source else None
        if revision is not None and revision not in self.source_revisions:
            run_io('agent_source_revision', time.monotonic()+self.remaining(),
                   directory=str(self.directory), current=str(self.source),
                   files=files, base_version=self.identity)
            self.source_revisions.add(revision)
        self.index += 1
        write_json(self.sandbox.workspace / 'input.json', {'state': state, 'context': context, 'response': response})
        output = self.sandbox.workspace / 'result.json'
        if output.exists():
            output.unlink()
        code = f'''import sys,json,importlib.util,os
from pathlib import Path
source=Path({str(self.source)!r})
sys.path.insert(0,str(source))
coverage={{}}
def trace(frame,event,arg):
    path=Path(frame.f_code.co_filename)
    if event=='line' and path.is_relative_to(source):
        coverage.setdefault(str(path.relative_to(source)),set()).add(frame.f_lineno)
    return trace
sys.settrace(trace)
spec=importlib.util.spec_from_file_location('entry',source/'entry.py')
module=importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
inputs=json.loads(Path('input.json').read_text())
result=module.step(**inputs)
sys.settrace(None)
Path('result.json').write_text(json.dumps({{'result':result,'coverage':{{k:sorted(v) for k,v in coverage.items()}}}}))
'''
        seconds = min(30, self.remaining())
        if seconds <= 0:
            raise BudgetExceeded('Agent step has no allotted time left')
        outcome = self.sandbox.run(code, seconds)
        if self.mutable_source:
            try:
                after, source_error = hashes(self.source), None
            except Exception as exc:
                after, source_error = None, f'{type(exc).__name__}: {exc}'
            self.journal.add('agent_source_observed', version=self.identity, step=self.index,
                             source=str(self.source), before=files, after=after, error=source_error,
                             source_revision=revision, process=outcome, **self.attribution)
        if outcome['returncode'] or not output.is_file():
            self.journal.add('agent_source_failed', version=self.identity, step=self.index,
                             files=files, source_revision=revision, source=str(self.source),
                             allotted_seconds=seconds, process=outcome, **self.attribution)
            detail = (f"returncode={outcome['returncode']}, reason={outcome.get('reason')}, "
                      f"allotted_seconds={seconds:.3f}, log={outcome.get('log')}: "
                      + outcome['stdout'][-2500:])
            if outcome.get('reason') == 'timeout' and self.remaining() <= 0:
                raise BudgetExceeded('Agent step reached allotted deadline: ' + detail)
            raise AgentProcessFailed('Agent process failed: ' + detail)
        assert_plain_tree(self.sandbox.workspace)
        if output.stat().st_size > AGENT_TRANSPORT_BYTES:
            rejected = self.directory.parent / 'protocol-errors' / f'{self.directory.name}-output-{self.index:04d}.json'
            rejected.parent.mkdir(exist_ok=True)
            output.replace(rejected)
            rejected.chmod(0o444)
            self.journal.add('agent_transport_rejected', version=self.identity, step=self.index,
                             bytes=rejected.stat().st_size, limit_bytes=AGENT_TRANSPORT_BYTES,
                             raw_result=str(rejected))
            raise AgentTransportExceeded('Agent state and request exceeded the combined 8 MiB transport limit. '
                                         'The previous accepted state is unchanged; revise the returned state/request.')
        result = json.loads(output.read_text())
        value = result['result']
        if not isinstance(value, dict) or set(value) != {'state', 'request'} or not isinstance(value['request'], dict):
            raise ValueError('step must return exactly state and request')
        self.journal.add('agent_source_executed', version=self.identity, step=self.index,
                         source=str(self.source), files=files, coverage=result['coverage'], process=outcome,
                         source_revision=revision,
                         **self.attribution)
        return value


class Session:
    def __init__(self, config, store, client, evaluation, gpu, journal, directory, *, research_started=None,
                 inherited_experience=None, memory=None):
        self.config, self.store, self.client = config, store, client
        self.evaluation, self.gpu, self.journal = evaluation, gpu, journal
        self.directory = Path(directory)
        # Notes distilled after an earlier chain task; the host shows them to research sessions.
        self.inherited_experience = inherited_experience
        self.memory = memory
        self.has_baseline = False
        self.check_index = 0
        self.session_info = None
        self.tool_calls = 0
        self.stage_deadline = self.action_deadline = None
        self.finalization_reserve = 0
        self.finalizing = False
        self.research_closed = False
        self.selection_only = False
        self.distillation = False
        self.startup_seconds = {}
        self.research_started = time.monotonic() if research_started is None else research_started
        self.research_finished = None
        self.stage_started = None
        # Failed provider attempts return their time to whichever clock the call ran on.
        if client is not None:
            client.infrastructure_clock = self.exclude_infrastructure_time

    def exclude_infrastructure_time(self, seconds):
        research = not (self.post_research or self.research_closed)
        credited = self.evaluation.exclude_infrastructure_time(seconds, research=research)
        if self.stage_deadline is not None:
            self.stage_deadline += credited
        if self.action_deadline is not None:
            self.action_deadline += credited
        return credited

    def close_research(self):
        """Freeze elapsed research time before the separate final-selection clock."""
        if self.research_finished is None:
            self.research_finished = time.monotonic()
        self.research_closed = True

    @property
    def post_research(self):
        """Final selection and chain distillation run on their own clocks after research."""
        return self.selection_only or self.distillation

    @staticmethod
    def candidate_table(runs, eligible):
        """Bind each displayed MAT_05 score to the exact validated artifact."""
        return [dict(artifact=e['artifact'], mse_x1000=e['raw_scores']['sunset_1']['MSE_x1000'],
                     cohort=e['validation_cohort']['sha256'], samples=e['validation_cohort']['samples'],
                     actual_edit=run.get('data_execution', {}).get('edit_summary', '')[:240])
                for run in runs for e in run.get('evaluations', []) if e.get('artifact') in eligible]

    def save_selection(self, artifact, decision, deadline):
        current = run_io('hashes', deadline, source=artifact['workspace'])
        if current != artifact['files']:
            raise ValueError('Selected artifact changed since validation')
        write_json(self.evaluation.directory/'meta_selection.json', decision)
        self.evaluation.meta_selection = decision
        self.journal.add('meta_final_selection', **decision)

    def host_selection(self, runs, identity, previous=None):
        """After research, use the same eligibility and source checks as a Meta selection."""
        if not self.research_closed:
            raise ValueError('Research must be closed before selection')
        eligible, _ = self.evaluation.selection_candidates(runs)
        table = self.candidate_table(runs, eligible)
        if not table:
            raise ValueError('No verified candidate remains')
        source = 'only_eligible' if len(table) == 1 else 'host_fallback'
        # Different validation cohorts are not comparable. Prefer the first verified cohort.
        comparable = [row for row in table if row['cohort'] == table[0]['cohort']]
        chosen = min(comparable, key=lambda row: (row['mse_x1000'], row['artifact']))
        reason = ('Only verified validation artifact' if len(table) == 1 else
                  'Lowest verified MSE_x1000 on the first eligible validation cohort, ties by artifact ID')
        decision = dict(**chosen, source=source, reason=reason, meta_version=identity,
                        run_id='M-final', phase='final_selection', outside_research_budget=True,
                        selected_at=time.time())
        artifact, comparison = self.evaluation.select_submission(runs, decision)
        if artifact is None:
            raise ValueError(comparison['error'])
        self.save_selection(artifact, decision, time.monotonic()+30)
        if self.memory:
            self.memory.save_fallback_note('M-final', source='host_evidence')
        return dict(run_id='M-final', status='finished', error=None, trace=[], final_selection=decision,
                    review_status=(previous or {}).get('status'), review_error=(previous or {}).get('error'))

    def finish_without_submission(self, reason, identity, run_id, phase):
        """Accept an explicit final-review finish only when no validated choice exists."""
        if not self.research_closed or self.distillation:
            return False
        eligible, comparison = self.evaluation.selection_candidates(self.store.records())
        if eligible:
            return False
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError('Explain why no validated artifact is available')
        outcome = dict(status='no_submission', reason=reason, meta_version=identity,
                       run_id=run_id, phase=phase, outside_research_budget=True,
                       eligible=0, comparison=comparison, time=time.time())
        write_json(self.evaluation.directory/'meta_no_submission.json', outcome)
        self.journal.add('meta_no_submission', **outcome)
        return True

    def remaining(self):
        seconds = float('inf') if self.post_research else self.evaluation.remaining()
        deadline = self.stage_deadline if self.finalizing else self.action_deadline
        return max(0, min(seconds, deadline-time.monotonic())) if deadline is not None else seconds

    def evaluation_remaining(self):
        """A Task's scoring and its closing evaluation share the stage deadline."""
        return self.remaining()

    def deadline_status(self):
        if not self.post_research and self.evaluation.remaining() <= 0:
            return 'budget_exhausted'
        if self.stage_deadline is not None and self.remaining() <= 0:
            return 'stage_deadline'
        return None

    def check_start_time(self, kind):
        needed = max(1, 1.2*self.startup_seconds.get(kind, 0))
        if not self.post_research and self.evaluation.remaining() < needed:
            raise BudgetExceeded('Insufficient research time to start another stage')
        if self.remaining() < needed:
            raise StageDeadlineReached('Insufficient stage time for startup')

    def io_failure(self, exc):
        status = self.deadline_status() or 'failed'
        scope = {'budget_exhausted': 'research', 'stage_deadline': 'stage'}.get(status, 'operation')
        return status, str(exc), dict(category='deadline', operation=exc.operation,
                                      expires=exc.expires, scope=scope)

    def resources(self, calls_left):
        now = time.monotonic()
        research_end = now if self.research_finished is None else self.research_finished
        result = {'remaining_solve_seconds': 0 if self.research_closed else self.evaluation.remaining(),
                'research_elapsed_seconds': max(0, research_end - self.research_started),
                'stage_elapsed_seconds': max(0, now - self.stage_started) if self.stage_started is not None else None,
                'research_closed': self.research_closed,
                'final_selection_only': self.selection_only,
                'chain_distillation': self.distillation,
                'remaining_action_seconds': self.remaining(),
                'experiment': research_budget(self.config),
                'session': self.session_info,
                'shared_wall_deadline_utc': (
                    datetime.fromtimestamp(time.time() + self.evaluation.wall_remaining(), timezone.utc).isoformat()
                    if self.evaluation.wall_deadline is not None else None),
                'session_calls_left': calls_left,
                'max_tool_calls': None,
                'tool_calls_used': self.tool_calls,
                'tool_calls_left': None,
                'hardware': {'gpu': self.gpu, 'cuda_device': 'cuda:0' if self.gpu is not None else None,
                             'gpu_slots_per_gpu': self.config.get('gpu_slots_per_gpu', 2),
                             'sandbox_resources': self.config.get('sandbox_resources', {}),
                             'gpu_is_shared': self.config.get('gpu_slots_per_gpu', 2) > 1,
                             'memory_enforcement': (
                                 'sampled process-tree RSS watchdog; not a hard cgroup cap'
                                 if self.config.get('sandbox_resources', {}).get('memory_limit_bytes') else
                                 'No per-sandbox memory cap; sampled process-tree RSS is reported')},
                'budget': self.client.budget.snapshot()}
        if self.stage_deadline is not None:
            result.update(stage_remaining_seconds=max(0,self.stage_deadline-time.monotonic()),
                          stage_action_remaining_seconds=max(0,self.action_deadline-time.monotonic()),
                          host_finalization_reserve_seconds=self.finalization_reserve)
        return result

    def check(self, candidate, context, *, deadline=None):
        self.check_index += 1
        before = self.store.syntax(candidate)
        proc = ProcessAgent(self.config, self.store.candidate(candidate),
                            self.directory / 'checks' / f'{self.check_index:04d}', self.gpu,
                            self.journal, candidate, self.remaining if deadline is None else
                            lambda: max(0, deadline-time.monotonic()))
        result = proc.step({}, {**context, 'context_policy': load_policy(self.store.candidate(candidate)),
                               'resources': self.resources(1)}, None)
        kind = self.store.candidates[candidate]['kind']
        if result['request'].get('op') not in (TASK_OPS if kind == 'task' else META_OPS):
            raise ValueError('Candidate requested an invalid capability')
        if result['request']['op'] == 'llm':
            self.prepare_messages(result['request'].get('messages'))
        if hashes(self.store.candidate(candidate)) != before:
            raise RuntimeError('Candidate changed while being checked')
        checks = {'ok': True, 'files': before, 'initial_request': result['request']['op'],
                  'checks': ['plain_tree', 'python_syntax', 'isolated_import', 'step_protocol', 'capability'],
                  'directory': str(proc.directory)}
        self.journal.add('candidate_checked', candidate=candidate, checks=checks)
        return checks

    @staticmethod
    def validate_messages(messages):
        if not isinstance(messages, list) or not messages:
            raise ValueError('llm requires messages')
        for index, message in enumerate(messages):
            if not isinstance(message, dict) or set(message) != {'role', 'content'} or message['role'] not in ('system', 'user', 'assistant') or not isinstance(message['content'], str):
                raise ValueError(f'Invalid LLM message at index {index}: require role '
                                 '(system/user/assistant) and string content only')

    @staticmethod
    def prepare_messages(messages):
        """Project private state annotations out of the API protocol, without editing state.

        Evolved agents may annotate messages (e.g. _bound_note). Only private
        underscore-prefixed keys are stripped; unsupported API fields, roles,
        and non-string content are still rejected rather than silently lost.
        """
        prepared = ([{k: v for k, v in message.items() if not (isinstance(k, str) and k.startswith('_'))}
                     if isinstance(message, dict) else message for message in messages]
                    if isinstance(messages, list) else messages)
        Session.validate_messages(prepared)
        return prepared

    def run(self, kind, identity, meta_version, run_id, context, max_calls, artifact_parent=None, allow_meta=False, session_info=None):
        selection_only = bool(context.get('final_selection_only'))
        distillation = bool(context.get('chain_distillation'))
        if selection_only and (kind != 'meta' or not self.research_closed or allow_meta):
            raise ValueError('Final selection requires closed research and a read-only Meta session')
        if distillation and (kind != 'meta' or not self.research_closed or selection_only or artifact_parent):
            raise ValueError('Chain distillation requires closed research and a Meta development session')
        if self.research_closed and not (selection_only or distillation):
            raise ValueError('Research is closed; only final Meta selection or chain distillation is allowed')
        self.session_info = session_info or {'run_id': run_id, 'kind': kind,
            'phase': 'final_selection' if selection_only else 'chain_distillation' if distillation else
                     ('task_execution' if kind == 'task' else 'evolution')}
        self.stage_started = time.monotonic()
        self.tool_calls = 0
        # Research always reads the live shared clock; never freeze its remainder
        # into a new session clock or subtract a per-stage closing reserve.
        limit = (meta_selection_seconds(self.config) if selection_only else
                 self.config.get('chain_distillation_seconds', DISTILLATION_SECONDS) if distillation else None)
        if not (selection_only or distillation):
            limit, calls = ((TASK_STAGE_SECONDS, TASK_STAGE_CALLS) if kind in ('task', 'data')
                            else (META_STAGE_SECONDS, META_STAGE_CALLS))
            max_calls = min(max_calls, calls) if max_calls is not None else calls
        self.selection_only = selection_only
        self.distillation = distillation
        self.stage_deadline = time.monotonic()+limit if limit is not None else None
        if selection_only:
            self.evaluation.meta_selection = None
        self.finalization_reserve = 0
        self.action_deadline = self.stage_deadline
        self.finalizing = False
        try:
            if session_info:
                context = {**context, 'session_info': session_info}
            return self._run(kind, identity, meta_version, run_id, context, max_calls, artifact_parent, allow_meta)
        finally:
            self.session_info = None
            self.stage_started = None
            self.stage_deadline = self.action_deadline = None
            self.finalization_reserve = 0
            self.finalizing = False
            self.selection_only = False
            self.distillation = False

    def _run(self, kind, identity, meta_version, run_id, context, max_calls, artifact_parent, allow_meta):
        phase = ('final_selection' if self.selection_only else 'chain_distillation' if self.distillation else
                 ('task_execution' if kind == 'task' else 'evolution'))
        split = bool(context.get('data_agent'))
        round_plan = context.get('round_plan', {})
        data_info = dict(context.get('data_execution', {}))
        before = {}
        original_sections = {}
        selection = {}
        if kind == 'data':
            phase = 'data_execution'
        skip_task = split and kind == 'task' and 'task' not in round_plan['agents']
        base = self.directory / run_id
        base.mkdir(parents=True, exist_ok=False)
        workspace = base / 'workspace'
        artifacts, evaluations, trace, visible = [], [], [], []
        submitted = {}
        plan = None
        protocol_feedback = None
        state, response, status, error, summary = {}, None, 'call_allocation', None, None
        failure = development = None
        task_source = source_archive = source_archive_error = None
        begin = time.monotonic()
        cost_before = self.client.budget.snapshot()
        calls = rejected_messages = 0
        experiment_finished = False
        handoff = None
        deadline_handoff = False
        fallback = None
        baseline_source = None
        memory_retry = False
        failures = StageFailures(kind, baseline=run_id == 'T00')
        reference = {}
        original_parent = None
        parent_workspace = None
        model_diff = None
        demo_hash = None
        action = 'baseline' if run_id == 'T00' else 'other'
        repair = context.get('repair_plan') or {}

        def snapshot(deadline):
            attempt = base / 'attempts' / f'{len(artifacts):04d}'
            files = run_io('snapshot', deadline, source=str(workspace), target=str(attempt/'workspace'))
            artifact = {'id': run_id + '-A' + str(len(artifacts)), 'workspace': str(attempt / 'workspace'),
                        'files': files, 'task_version': identity, 'meta_version': meta_version}
            artifacts.append(artifact)
            write_json(attempt / 'artifact.json', artifact)
            return attempt, artifact

        def inspect_model():
            nonlocal model_diff
            if model_diff is None:
                model_diff = run_io('model_diff', time.monotonic()+self.remaining(), workspace=str(workspace),
                                    parent_workspace=parent_workspace, parent_artifact=artifact_parent, stage=run_id)
                if run_id == 'T00':
                    reference['model_fingerprint'] = model_diff.get('parent_fingerprint')
            return model_diff

        def check_data_submission():
            required = repair.get('original_action', action)
            # A joint labels + predictor round needs only the purchase from Data.
            plan = round_plan
            if action == 'repair' and selection and (required == 'labels' or (
                    required == 'combined' and 'pipeline' not in repair.get('required_sections', []))):
                plan = {**round_plan, 'action': 'labels'}
            check_edits(plan, before, versions(workspace), bool(selection))
            if required == 'features':
                problem = model_edit_error('features', reference, inspect_model(), original_parent=original_parent)
                if problem:
                    raise ValueError(problem)
            if (required == 'pipeline' or (required == 'combined' and 'task' not in round_plan['agents']
                    and 'pipeline' in repair.get('required_sections', []))) and (
                    versions(workspace)['pipeline'] == before['pipeline']):
                raise ValueError('Apply the original pipeline change before handoff')

        def check_task_submission():
            """Check the submitted edit without executing scientific code or returning a score to Task."""
            required = repair.get('original_action', action)
            problem = model_edit_error(required, reference, inspect_model(), original_parent=original_parent)
            if problem:
                raise ValueError(problem)
            if split and repair.get('required_sections'):
                current_sections = versions(workspace)
                for section in repair['required_sections']:
                    if original_sections.get(section) == current_sections[section]:
                        raise ValueError(f'Repair must implement the original {section} edit')
            if split and not skip_task and before and versions(workspace)['predictor'] == before['predictor']:
                raise ValueError('Change predictor logic with replace_model_code or rewrite_model.')

        def evaluate_submission():
            nonlocal baseline_source
            deadline = time.monotonic() + self.evaluation_remaining()
            cohort = None
            if hasattr(self.evaluation, 'evidence'):
                cohort = self.evaluation.validation_cohort(deadline=deadline)
            attempt, artifact = snapshot(deadline)
            try:
                history = self.store.records()
                self.evaluation.historical_artifacts = [a for r in history for a in r.get('artifacts', [])] + artifacts[:-1]
                if hasattr(self.evaluation, 'record_execution'):
                    self.evaluation.record_execution(
                        dict(run_id=run_id, artifact_parent=artifact_parent, trace=trace), history)
                feedback = self.evaluation.evaluate(attempt, timeout=self.evaluation_remaining())
            except Exception as exc:
                feedback = {'error': f'{type(exc).__name__}: {exc}', 'validation_cohort': cohort}
            feedback.update({'artifact': artifact['id'], 'task_version': identity, 'meta_version': meta_version,
                             'automatic': True, 'model_fingerprint': model_diff['model_fingerprint'],
                             'feature_fingerprint': model_diff.get('feature_fingerprint'),
                             'snapshot': str(attempt), 'valid_primary_score': valid_score(feedback, self.evaluation.state.primary_table)})
            if run_id == 'T00':
                baseline_source = 'example_initial' if artifact['files'].get('model.py') == demo_hash else 'task_generated'
                feedback['baseline_source'] = baseline_source
            if feedback['valid_primary_score']:
                self.has_baseline = True
            evaluations.append(feedback)
            write_json(attempt / 'score.json', feedback)
            # The artifact is sealed by the bounded snapshot worker. Replay outputs
            # remain separate and are never reused as scientific artifacts.
            self.journal.add('evaluation', run_id=run_id, **feedback)
            if handoff is not None:
                handoff['artifact'] = artifact['id']
                self.journal.add('data_request_snapshot', run_id=run_id, artifact=artifact['id'],
                                 evaluated=feedback['valid_primary_score'])

        def recover_meta(reason):
            # Reuse the published Task and keep the submitted model available for repairs.
            # A deadline may expire before the Meta checkout was created.
            parent = reusable_parent(self.store.records()) if self.config.get('reuse_artifacts') else None
            parent = context.get('failure_report', {}).get('rollback_artifact') or parent
            if parent:
                artifact = self.store.artifact(parent, deadline=time.monotonic()+self.evaluation.remaining())
            submitted['task'] = dict(version=context['current_task'], artifact_parent=parent,
                                     decision='retain', reason=reason, source='host_fallback')
            if not split:
                return self.memory.recover(run_id, reason) if self.memory else None
            source = (Path(artifact['workspace']) / 'model.py').read_text(
                encoding='utf-8') if parent else ''
            attempted = {(r.get('round_plan') or {}).get('strategy') for r in self.store.records()
                         if r.get('round_plan')}
            recovery = fallback_plan(context, source, reason, attempted)
            recovery['intent'] = intent(recovery)
            if context.get('research', {}).get('q_pool', {}).get('assessment_required'):
                recovery['sampling_rationale'] = 'Host fallback cannot authorize new Q labels. Retain training data.'
            if self.memory:
                self.memory.save_fallback_note(run_id)
                recovery.update(memory_id=self.memory.latest, round_memory_id=self.memory.latest)
            return recovery

        def publish_successors(summary, *, deadline=None, allow_empty_experience=False):
            # Validate remaining required and optional updates before publishing.
            staged = []
            for successor_kind, candidate, parent in development.candidates(summary, exclude=submitted,
                    deadline=deadline if deadline is not None else time.monotonic()+self.remaining()):
                info = self.store.candidates[candidate]
                checks = self.check(candidate, context, deadline=deadline)
                if successor_kind == 'task' and context.get('failure_report', {}).get('replan'):
                    parent = context['failure_report']['rollback_artifact']
                    self.store.artifact(parent, deadline=deadline or time.monotonic()+self.remaining())
                staged.append((successor_kind, candidate, parent, info, checks))
            if self.distillation:
                # A chain handoff is all-or-nothing: notes and final Agent sizes pass before publication.
                experience = development.experience(required=not allow_empty_experience)
                for _, candidate, *_ in staged:
                    check_bundle(self.store.candidate(candidate))
                if not any(item[0] == 'meta' for item in staged):
                    check_bundle(self.store.version(context['current_meta'])[0] / 'source')
            for successor_kind, candidate, parent, info, checks in staged:
                published = self.store.publish(successor_kind, self.store.candidate(candidate),
                            base=info['base_version'], sources=info['source_versions'],
                            author=identity, rationale=info['rationale'], checks=checks,
                            source_run=info.get('source_run'))
                submitted[successor_kind] = {
                    'version': published, 'artifact_parent': parent,
                    'source_run': info.get('source_run'),
                    'decision': 'retain' if published == context['current_' + successor_kind] else 'update',
                    'reason': str(summary)}
            if self.distillation:
                submitted['experience'] = dict(text=experience, sha256=sha256_text(experience),
                                               characters=len(experience))

        try:
            # Even a deadline reached during setup must leave a checkout to transfer.
            if not self.distillation:
                self.check_start_time(kind)
            if not skip_task and hasattr(self.client, 'ensure_running'):
                self.client.ensure_running(self.remaining())
            if self.memory and not self.distillation:
                memory_context = self.memory.context(kind, run_id)
                if memory_context:
                    context = {**context, 'memory': memory_context}
            if not self.selection_only:
                context = {**context, 'final_submission': self.evaluation.submission_contract()}
                if hasattr(self.evaluation, 'evidence') and not self.distillation:
                    if run_id == 'T00':
                        context['baseline'] = self.evaluation.prepare_baseline()
                        self.journal.add('baseline_prepared', run_id=run_id,
                                         cohort=self.evaluation.validation_cohort(),
                                         training_records=context['baseline']['training_records'])
                    context = {**context, 'annotation': self.evaluation.annotation_status()}
            source, manifest = self.store.version(identity)
            policy = load_policy(source / 'source')
            context = {**context, 'context_policy': policy}
            agent_source = source / 'source'
            if kind == 'task':
                task_source = base / 'agent' / 'source'
                run_io('copy', time.monotonic()+self.remaining(),
                       source=str(agent_source), target=str(task_source))
                agent_source = task_source
                context = {**context, 'agent_source_dir': str(task_source)}
            proc = ProcessAgent(self.config, agent_source, base / 'agent', self.gpu,
                                self.journal, identity, self.remaining,
                                attribution=dict(run_id=run_id, agent_kind=kind, phase=phase),
                                mutable_source=kind == 'task')
            if kind in ('task', 'data'):
                strategy = (context.get('memory', {}).get('strategy') or context.get('strategy') or {})
                action = round_plan.get('action', strategy.get('action', action))
                if artifact_parent or repair.get('original_parent'):
                    scores = {e['artifact']: e for r in self.store.records() for e in r.get('evaluations', [])}
                    reference = scores.get(artifact_parent, {})
                    if repair.get('original_parent'):
                        original_parent = scores[repair['original_parent']]
                        if split and repair.get('required_sections'):
                            original_sections = versions(self.store.artifact(
                                repair['original_parent'], deadline=time.monotonic()+self.remaining())['workspace'])
                if artifact_parent:
                    artifact = self.store.artifact(artifact_parent, deadline=time.monotonic()+self.remaining())
                    parent_workspace = artifact['workspace']
                    self.check_start_time(kind)
                    inherited = parent_workspace
                    if kind == 'task' and data_info.get('status') == 'finished':
                        inherited = self.directory / data_info['stage'] / 'workspace'
                    run_io('copy', time.monotonic()+self.remaining(), source=str(inherited), target=str(workspace))
                else:
                    workspace.mkdir()
                self.journal.add('artifact_reuse', run_id=run_id, artifact_parent=artifact_parent,
                                 agent_base=manifest['base_version'], auto_inherit=False)
                context = {**context, 'workspace': str(workspace),
                           'output_dir': str(workspace / 'output')}
                if run_id == 'T00':
                    from benchmarks.naturebench_active.baseline import example_source
                    written = run_io('write_model', time.monotonic()+self.remaining(),
                                     workspace=str(workspace), source_lines=example_source('T00').splitlines())
                    if written.get('error'):
                        raise ValueError(written['error'])
                    demo_hash = written['sha256']
                    self.journal.add('baseline_seeded', run_id=run_id, **written)
                if split:
                    if not artifact_parent and run_id != 'T00':
                        raise ValueError('A routed round requires a parent artifact')
                    if data_info.get('status') not in (None, 'skipped', 'finished'):
                        raise ValueError('Data stage failed: ' + str(data_info.get('error') or data_info['status']))
                    before = versions(workspace)
                    if kind == 'data' or run_id == 'T00':
                        context = {**context, 'profile': profile(self.evaluation.evidence.pool)}
                    if kind == 'task':
                        data_info.setdefault('before', before)
                        if run_id == 'T00':
                            data_info.update(profile=context['profile'], status='baseline')
            else:
                if hasattr(self.evaluation, 'evidence') and not self.distillation:
                    records = self.store.records()
                    eligible, candidates = self.evaluation.selection_candidates(records)
                    rows = self.candidate_table(records, eligible)
                    if self.selection_only:
                        context = {**context, 'eligible_models': rows}
                    elif split:
                        tasks = [r for r in records if r['kind'] == 'task']
                        coverage = next((r['data_execution']['profile'] for r in reversed(tasks)
                                         if r.get('data_execution', {}).get('profile')), {})
                        research = planning_context(tasks, rows, coverage,
                                                    self.evaluation.annotation_status()['annotations_remaining'])
                        default_parent = reusable_parent(records)
                        research['default_parent'] = default_parent
                        research['recent_interventions'] = [
                            dict(stage=r['run_id'], action=r['round_plan'].get('action'),
                                 edit=r.get('data_execution', {}).get('edit_summary', '')[:180],
                                 labels=r.get('data_execution', {}).get('labels_added', 0))
                            for r in tasks[-4:] if r.get('round_plan')]
                        if default_parent:
                            artifact = self.store.artifact(default_parent, deadline=time.monotonic()+self.remaining())
                            research['interface'] = model_interface((Path(artifact['workspace']) / 'model.py').read_text(encoding='utf-8'))
                        context = {**context, 'research': research}
                    context = {**context, 'final_selection_candidates': candidates,
                               'current_final_selection': getattr(self.evaluation, 'meta_selection', None)}
                if self.selection_only:
                    # No writable Agent checkout, scientific sandbox or data view.
                    public = base / 'selection_interface'
                    write_json(public / 'context.json', context)
                    write_json(public / 'history.json', {'runs': [self.store.record_index(r) for r in self.store.records()]})
                    (public / 'README.md').write_text(
                        'Research is closed. Use list_history, read_record, read_version and read_artifact '
                        'to inspect existing evidence; list_history_files and read_history_file provide '
                        'completed model conversations and full command logs on demand. '
                        'Then use finish_experiment with the selected artifact and your comparison. '
                        'If no eligible artifact exists, use finish with a summary explaining the missing submission. '
                        'Only read-only history access, get_time and selection are allowed. Test is unavailable.\n')
                    seal(public)
                    context = {**context, 'eval_path': str(public / 'history.json'),
                               'interface_path': str(public / 'README.md')}
                else:
                    notes = None
                    if self.distillation:
                        notes = self.inherited_experience['text'] if self.inherited_experience else ''
                    development = Development(self.config, self.store, base, context, self.gpu,
                                              source / 'source', allow_meta, experience=notes)
                    context = {**context, **development.context()}
            visible = [r['run_id'] for r in self.store.records()]
            context = {**context, 'agent_version': identity, 'meta_version': meta_version,
                       'visible_history': visible, 'artifact_parent': artifact_parent,
                       'source_files': manifest['files'], 'kind': kind}
            write_json(base / 'context.json', context)
            tool_results = ToolResults(base / 'tool-results', run_id, policy=policy)
            if kind == 'task':
                timing = stage_timing(self.config, kind, run_id)
            elif self.distillation:
                timing = distillation_timing(context['chain'], context['mode'],
                                             self.config.get('chain_distillation_seconds', DISTILLATION_SECONDS))
            elif context.get('final_selection_only'):
                selection_timing = (
                    'Please complete it promptly. '
                    if self.stage_deadline is None else
                    'This review has its own configured time limit after the research budget. ')
                timing = ('FINAL META REVIEW. Compare historical research and select the final artifact. '
                          'No successor is required or published in this session. Research is closed. '
                          'Only read-only history access, get_time and selection are allowed: no shell, Python tools, '
                          'file edits, training, label queries, data fetching or re-evaluation. '
                          'Use finish_experiment with an eligible existing artifact '
                          'ID and a comparison reason. If eligible_artifacts is zero, use finish with a summary '
                          'explaining why no validated submission is available; this closes the review without Test. ' + selection_timing +
                          'API usage still counts against the same cumulative ledger and limits. Test is '
                          'unavailable. Candidate scores with different cohort hashes may not be directly '
                          'comparable. list_history exposes the run index; list_history_files and '
                          'read_history_file expose completed model/tool transcripts. The '
                          'initial eligible_models table binds each score to its own artifact.\n'
                          + encoded({'current_final_selection': context.get('current_final_selection'),
                                     'eligible_artifacts': context.get('final_selection_candidates', {}).get('eligible', 0),
                                     'visible_research_runs': visible}))
            else:
                timing = stage_timing(self.config, kind, run_id)
            if split and kind in ('data', 'task'):
                timing = ('All stages share the research clock. Use your permitted tools and return a concise '
                          'handoff. The host runs one evaluation after all scheduled edits.')
            experience = (render_experience(self.inherited_experience)
                          if self.inherited_experience and phase in ('task_execution', 'evolution') else None)
            prompt_context = PromptContext(timing, self.resources(max_calls), tool_results,
                                           final_submission=context.get('final_submission'), policy=policy,
                                           experience=experience)

            self.startup_seconds[kind] = time.monotonic() - begin
            self.journal.add('session_start', run_id=run_id, agent_kind=kind, version=identity, meta_version=meta_version,
                             max_calls=max_calls, max_tool_calls=None, visible_history=visible,
                             session_info=self.session_info, phase=phase, context_policy=policy)
            if skip_task:
                check_task_submission()
                summary = 'Host evaluated the unchanged demo.' if run_id == 'T00' else data_info.get('summary')
                status = 'finished'
                self.journal.add('task_skipped', run_id=run_id, reason='No predictor edit scheduled')
            for turn in (() if skip_task else itertools.count()):
                if not self.post_research and (self.evaluation.remaining() <= 0 or self.evaluation.state.should_skip):
                    raise BudgetExceeded('Shared solve time exhausted or official skip requested')
                if self.remaining() <= 0:
                    raise StageDeadlineReached('Configured stage action deadline reached')
                current_context = {**context, 'resources': self.resources(None if max_calls is None else max_calls - calls)}
                if protocol_feedback:
                    current_context['agent_protocol_error'] = protocol_feedback
                prompt_context.observe_resources(current_context['resources'])
                try:
                    result = proc.step(state, current_context, response)
                except AgentTransportExceeded as exc:
                    protocol_feedback = {'error': str(exc), 'code': 'agent_transport_limit',
                                         'limit_bytes': AGENT_TRANSPORT_BYTES}
                    response = {**protocol_feedback, 'rejected_tool_result':
                                response.get('_tool_result') if isinstance(response, dict) else None}
                    error = failures.observe('transport', response)
                    if error:
                        status = 'retry_limit'
                        break
                    continue
                protocol_feedback = None
                state, request = result['state'], result['request']
                op = request.get('op')
                if op not in ('llm', 'finish', 'tool_error'):
                    # Failed/denied tool attempts count; API calls, retries and
                    # host finalization do not count as Agent tool calls.
                    self.tool_calls += 1
                allowed = TASK_OPS if kind == 'task' else META_OPS
                if kind == 'data':
                    allowed = DATA_OPS
                if split:
                    allowed = allowed - {'query_labels', 'request_labels', 'select_validation', 'write_model'}
                    if kind == 'task':
                        allowed = allowed | TASK_EDITS | INSPECT | {'read_predictor'}
                    if kind == 'meta':
                        allowed = (allowed - {'submit_candidate'}) | {'plan_next'}
                if context.get('final_selection_only'):
                    allowed = FINAL_SELECTION_OPS
                elif self.distillation:
                    allowed = DISTILLATION_OPS
                elif self.memory and kind == 'meta':
                    allowed = allowed | MEMORY_OPS
                stdout_path = None
                auto_submit = False
                if op == 'tool_error':
                    # The Agent could not parse or dispatch a model reply. No tool ran.
                    response = {'error': str(request.get('error', 'Invalid tool request'))[:4000]}
                elif op not in allowed:
                    response = {'error': f'Capability denied for {kind}: {op}'}
                elif (kind == 'meta' and self.memory and self.memory.pending and not self.post_research
                      and op in ('query_labels', 'submit_candidate', 'plan_next')
                      and not (op == 'plan_next' and context.get('failure_report', {}).get('needs_repair'))):
                    response = {'error': 'Call write_run_memory before applying a new strategy.'}
                elif op == 'select_validation' and run_id == 'T00':
                    response = {'error': 'T00 validation is already registered. Keep the baseline cohort.'}
                elif op == 'query_labels' and context.get('failure_report', {}).get('needs_repair'):
                    response = {'error': 'Repair the failed Task and obtain a valid evaluation before acquiring labels.'}
                elif op in ('request_labels', 'query_labels') and not self.has_baseline:
                    response = {'error': 'A valid baseline is required before requesting or acquiring labels. '
                                         'Repair the model and obtain a valid evaluation first.'}
                elif op == 'llm':
                    if max_calls is not None and calls >= max_calls:
                        break
                    try:
                        prepared = self.prepare_messages(request.get('messages'))
                        if 'history_review_segment' in request:
                            raise ValueError('Invalid complete-history review request')
                        purpose = None
                    except ValueError as exc:
                        # A malformed request is a protocol error that the agent
                        # can repair in the same session and cumulative budget.
                        detail = str(exc) + '. Repair the message list and retry; no API request was sent.'
                        response = {'error': detail, 'text': detail}
                        rejected_messages += 1
                        rejected_path = base / 'protocol-errors' / f'{rejected_messages:04d}.json'
                        write_json(rejected_path, {'request': request, 'error': detail})
                        rejected_path.chmod(0o444)
                        self.journal.add('agent_request_rejected', run_id=run_id, version=identity,
                                         op='llm', error=detail, raw_request=str(rejected_path))
                        error = failures.observe('llm', response)
                        if error:
                            status = 'retry_limit'
                            break
                        continue
                    messages, context_metrics = prompt_context.render(
                        prepared, self.resources(None if max_calls is None else max_calls - calls))
                    context_metrics['private_message_fields_removed'] = sum(
                        len(original) - len(clean) for original, clean in zip(request['messages'], prepared))
                    self.validate_messages(messages)
                    calls += 1
                    audit = base / 'prompt-audit' / f'{calls:04d}.json'
                    write_json(audit, {'original_messages': request['messages'], 'metrics': context_metrics})
                    self.journal.add('context_rendered', run_id=run_id, version=identity,
                                     next_api_call=self.client.budget.calls + 1,
                                     raw_prompt=str(audit), **context_metrics)
                    try:
                        options = {'purpose': purpose} if purpose else {}
                        response = {'text': self.client.complete(messages, kind, identity, self.remaining(), **options)}
                    except LocalQwenMemoryError as exc:
                        if memory_retry or not prompt_context.history:
                            raise
                        # Archive complete turns through the existing history mechanism.
                        # The next request keeps the task, system rules and recent evidence.
                        memory_retry = True
                        history = prompt_context.history
                        history.trigger = min(history.trigger, 24000)
                        history.recent = min(history.recent, 12000)
                        self.journal.add('local_qwen_history_reduced', run_id=run_id, call=self.client.budget.calls,
                                         trigger_chars=history.trigger, recent_chars=history.recent)
                        response = {'error': str(exc) + '. Retrying with less conversation history.'}
                    except APIOutputTruncated as exc:
                        response = {'error': str(exc), 'text': str(exc)}
                    except APIContextExceeded as exc:
                        response = {'error': str(exc), 'code': 'model_context_limit',
                                    'text': str(exc), 'repair_instruction': 'Revise the model request to fit provider capacity.'}
                        self.journal.add('agent_context_rejected', run_id=run_id, version=identity,
                                         call=self.client.budget.calls, error=str(exc))
                    # Raw requests/responses are already recorded with call ids.
                    self.journal.add('agent_llm', run_id=run_id, version=identity, call=self.client.budget.calls)
                    if response.get('error'):
                        error = failures.observe('llm', response)
                        if error:
                            status = 'retry_limit'
                            break
                    continue
                else:
                    try:
                        if op == 'write_run_memory':
                            response = self.memory.write_round({k: v for k, v in request.items() if k != 'op'}, run_id)
                        elif op == 'plan_next':
                            fields = {k: v for k, v in request.items() if k != 'op'}
                            routing = {}
                            if not context.get('failure_report', {}).get('needs_repair'):
                                exhausted = context.get('exhausted_strategies', [])
                                if split and context.get('exhausted_intents'):
                                    latest = context['exhausted_intents'][-1]
                                    if new_evidence(fields, context['research'], latest):
                                        exhausted = [s for s in exhausted if s != latest.get('strategy')]
                                check_new_strategy(fields, exhausted)
                            if split:
                                prior = context['completed_plan'] if context.get('failure_report', {}).get('needs_repair') else None
                                if prior:
                                    prior = {**prior, 'labels_added': context['labels_added']}
                                routing = route(fields, self.evaluation.annotation_status()['annotations_remaining'], prior)
                                research = context['research']
                                selected = fields.pop('parent_artifact', None)
                                if selected:
                                    if prior or selected not in research['eligible_parents'] or not fields.get('basis', '').strip():
                                        raise ValueError('Choose an eligible parent with a reason in basis outside repair rounds.')
                                    parent_info = self.store.artifact(selected, deadline=time.monotonic()+self.remaining())
                                    research = {**research, 'interface': model_interface(
                                        (Path(parent_info['workspace']) / 'model.py').read_text(encoding='utf-8'))}
                                    routing['parent_artifact'] = selected
                                routing['intent'] = validate_plan(fields, research, context.get('exhausted_intents', []), prior)
                                for key in ('operation', 'target', 'sampling_rationale'):
                                    if key in fields:
                                        value = fields.pop(key)
                                        if not isinstance(value, str) or len(value) > 800:
                                            raise ValueError(f'Invalid {key}')
                                        routing[key] = value
                                fields.pop('agents', None)
                                fields.pop('label_budget', None)
                            if self.memory:
                                proposed = self.memory.plan(fields, writer=run_id)
                            else:
                                from rsi.memory_policy import check_plan
                                fields.setdefault('action', 'repair')
                                fields.setdefault('problem', 'Repair failed round')
                                fields.setdefault('hypothesis', 'Fix the reported failure')
                                fields.setdefault('expected', 'unknown')
                                proposed = check_plan({**fields, 'memory_id': 'none'}, set())
                            proposed.update(routing)
                            publish_successors(proposed['strategy'])
                            if routing.get('parent_artifact'):
                                submitted['task']['artifact_parent'] = routing['parent_artifact']
                            plan = proposed
                            summary = plan['strategy']
                            status = 'finished'
                            trace.append({'turn': turn, 'request': request, 'response': {'status': 'accepted'},
                                          'tool_call': self.tool_calls})
                            break
                        elif op == 'get_time':
                            response = compact_budget(self.resources(None))
                        elif op == 'read_tool_result':
                            response = tool_results.read(request)
                        elif op in HISTORY | META_HISTORY:
                            response = self.store.query(request, identity, deadline=time.monotonic()+self.remaining())
                        elif op == 'bash':
                            response = bash(development.sandbox, request['command'], min(120, self.remaining()))
                            stdout_path = response.get('log')
                        elif op == 'editor':
                            response = development.editor({k: v for k, v in request.items() if k != 'op'},
                                                          min(30, self.remaining()))
                            stdout_path = response.get('log')
                        elif op == 'select_samples':
                            if selection or not self.has_baseline or not round_plan.get('label_budget'):
                                raise ValueError('No authorized Q batch remaining in this round')
                            evidence = self.evaluation.evidence
                            ids, info = select_batch(evidence.pool, request, round_plan['label_budget'])
                            receipt = evidence.query(ids, actor='data', reason=request['reason'], run_id=run_id,
                                                     deadline=time.monotonic()+self.remaining())
                            selection = dict(**info, query_id=receipt['query_id'], reason=request['reason'][:400],
                                             labels_added=receipt['newly_annotated'])
                            write_json(base / 'selection.json', dict(**selection, sample_ids=ids))
                            response = selection
                        elif split and op in ('read_predictor', 'read_model', 'read_pipeline'):
                            response = read_section(workspace, kind, request.get('offset', 0), request.get('limit', 16000))
                        elif op == 'read_model_interface':
                            response = model_interface((workspace / 'model.py').read_text(encoding='utf-8'))
                        elif op in ('read_model', 'read_full_model'):
                            response = read_text(safe_path(workspace, 'model.py'), request.get('offset', 0),
                                                 request.get('limit', 16000), deadline=time.monotonic()+self.remaining())
                        elif op == 'write_model' or op in DATA_EDITS | TASK_EDITS:
                            if split:
                                expected = {'old', 'new'}
                                if op.startswith('rewrite_'):
                                    expected = {'source'} if 'source' in request else {'source_lines'}
                                if set(request) - {'op'} != expected:
                                    raise ValueError(f'{op} requires only {sorted(expected)}')
                            if split and round_plan['action'] == 'labels':
                                raise ValueError('Preserve code for labels-only experiments')
                            lines = (assemble(workspace, kind, request.get('source_lines'), request.get('old'),
                                              request.get('new'), source_text=request.get('source')) if split else request['source_lines'])
                            response = run_io('write_model', time.monotonic()+self.remaining(),
                                              workspace=str(workspace), source_lines=lines)
                            if not response.get('error'):
                                model_diff = None
                                if split:
                                    # Preserve the last saved diff even if another required operation times out.
                                    inspect_model()
                        elif op in ALL_EVIDENCE_OPS:
                            if not hasattr(self.evaluation,'evidence'):
                                raise ValueError('Evidence tools are available only for active-label tasks')
                            if op == 'request_labels':
                                check_task_submission()
                            ids = request.get('sample_ids')
                            if request.get('sample_ids_file'):
                                if ids is not None:
                                    raise ValueError('Choose sample_ids or sample_ids_file, not both')
                                path = safe_path(workspace,request['sample_ids_file'])
                                ids = path.read_text().splitlines()
                            response = self.evaluation.evidence_dispatch(op, {**request, 'sample_ids': ids},
                                kind, run_id, self.remaining(), tool_call=self.tool_calls)
                            if split and op == 'fetch_data':
                                for row in response.get('records', []):
                                    if row.get('role') != 'train':
                                        row['label'] = None
                            if (kind == 'task' and op == 'request_labels'
                                    and response.get('status') == 'pending_meta_decision'
                                    and not response.get('error')):
                                handoff = {'reason': 'annotation_request', 'run_id': run_id,
                                           'request_tool_call': self.tool_calls,
                                           **{key: response[key] for key in ('request_path', 'request_id')
                                              if key in response}}
                                summary = ('Task handed off to Meta to decide an additional data/label request. '
                                           'Request reason: ' + request['reason'])
                        elif op == 'create_candidate':
                            if request['kind'] == 'meta' and not allow_meta:
                                raise ValueError('Meta evolution is disabled for this session')
                            response = {'candidate': self.store.create(request['kind'], request['base_version'],
                                        request.get('source_versions', []), request.get('rationale', ''),
                                        source_run=request.get('source_run'))}
                        elif op == 'read_file':
                            response = read_text(safe_path(self.store.candidate(request['candidate']), request['path']),
                                                 request.get('offset', 0), request.get('limit', 16000))
                        elif op == 'write_file':
                            self.store.edit(request['candidate'], request['path'], request['content'])
                            response = {'written': request['path']}
                        elif op == 'check_candidate':
                            response = self.check(request['candidate'], context)
                        elif op == 'submit_candidate':
                            candidate = request['candidate']
                            info = self.store.candidates[candidate]
                            if info['kind'] == 'meta' and not allow_meta:
                                raise ValueError('Meta evolution is disabled')
                            checks = self.check(candidate, context)
                            previous = self.store.version(info['base_version'])[1]['files']
                            changes = [p for p in sorted(previous.keys() | checks['files'].keys())
                                       if previous.get(p) != checks['files'].get(p)]
                            parent = request.get('artifact_parent')
                            if parent:
                                if info['kind'] != 'task':
                                    raise ValueError('Only Task may reuse scientific artifacts')
                                self.store.artifact(parent, deadline=time.monotonic()+self.remaining())
                            published = self.store.publish(info['kind'], self.store.candidate(candidate),
                                          base=info['base_version'], sources=info['source_versions'], author=identity,
                                          rationale=info['rationale'], checks=checks, source_run=info.get('source_run'))
                            submitted[info['kind']] = {
                                'version': published, 'artifact_parent': parent,
                                'source_run': info.get('source_run'),
                                'decision': 'retain' if published == context['current_' + info['kind']] else 'update',
                                'reason': request.get('reason', info['rationale'])}
                            response = {**submitted[info['kind']], 'changed_files': changes,
                                        'changed_python_files': [p for p in changes if p.endswith('.py')]}
                        elif op in ('select_final_artifact', 'finish_experiment'):
                            if not hasattr(self.evaluation, 'evidence'):
                                raise ValueError('Explicit final selection requires an active-label task')
                            if 'memory' in request:
                                if not self.memory or not self.memory.pending or op != 'finish_experiment':
                                    raise ValueError('No final round awaits a summary')
                                self.memory.validate_final_note(request['memory'])
                            elif op == 'finish_experiment' and self.memory and self.memory.pending:
                                raise ValueError('Include the last Task summary in finish_experiment.memory')
                            decision = dict(artifact=request.get('artifact'), reason=request.get('reason'),
                                            meta_version=identity, run_id=run_id, phase=phase,
                                            outside_research_budget=True, selected_at=time.time())
                            choices = [row['artifact'] for row in context['eligible_models']]
                            if choices and decision['artifact'] not in choices:
                                raise ValueError(f'Ineligible artifact. Choose one of {choices}')
                            artifact, comparison = self.evaluation.select_submission(self.store.records(), decision)
                            if artifact is None:
                                if (op == 'finish_experiment' and request.get('artifact') is None
                                        and self.finish_without_submission(request.get('reason'), identity, run_id, phase)):
                                    response = dict(status='no_submission', reason=request['reason'])
                                    self.journal.add('agent_action', run_id=run_id, version=identity,
                                                     turn=turn, request=request, response=response, tool_call=self.tool_calls)
                                    trace.append({'turn': turn, 'request': request, 'response': response,
                                                  'tool_call': self.tool_calls})
                                    experiment_finished = True
                                    status, summary = 'finished', request['reason']
                                    break
                                raise ValueError(comparison['error'])
                            row = next(row for row in context['eligible_models'] if row['artifact'] == decision['artifact'])
                            if split:
                                decision['meta_reason'] = decision['reason']
                                decision['reason'] = (f"Selected {row['artifact']} with MSE_x1000={row['mse_x1000']}. "
                                                      f"Recorded edit: {row['actual_edit'] or 'No added code recorded.'}")
                            decision.update(row, source='meta')
                            self.save_selection(artifact, decision, time.monotonic()+self.remaining())
                            response = dict(status='selected', **decision, comparison=comparison)
                            if op == 'finish_experiment':
                                experiment_finished = True
                                status, summary = 'finished', request['reason']
                        elif op == 'finish':
                            if kind == 'data':
                                check_data_submission()
                            elif kind == 'task':
                                check_task_submission()
                            elif context.get('final_selection_only'):
                                if (not getattr(self.evaluation, 'meta_selection', None)
                                        and not self.finish_without_submission(request.get('summary'), identity, run_id, phase)):
                                    raise ValueError('Select a validated artifact before finishing final review')
                            elif kind == 'meta':
                                if (self.memory or split) and not self.distillation:
                                    raise ValueError('Use write_run_memory, then plan_next to finish this Meta stage')
                                publish_successors(request.get('summary', ''))
                            summary = request.get('summary', '')
                            status = 'finished'
                            break
                        if split and op in DATA_EDITS | TASK_EDITS | {'select_samples'} and not response.get('error'):
                            if kind == 'task':
                                check_task_submission()
                                auto_submit = True
                            elif round_plan.get('label_budget') and not selection:
                                response = {**response, 'next_required': 'select_samples'}
                            elif (op == 'select_samples' and repair.get('original_action', action) == 'combined'
                                  and 'task' not in round_plan['agents'] and versions(workspace) == before):
                                response = {**response, 'next_required': 'replace_pipeline_code or rewrite_pipeline'}
                            else:
                                check_data_submission()
                                auto_submit = True
                            if auto_submit:
                                response = {**response, 'handoff': 'automatic'}
                    except BudgetExceeded:
                        raise
                    except (ValueError, TypeError, KeyError, OSError, RuntimeError, SyntaxError) as exc:
                        response = {'error': f'{type(exc).__name__}: {exc}'[:4000]}
                        if op == 'finish' and self.selection_only:
                            response['repair_instruction'] = ('Research is closed. Select an eligible existing artifact when available; '
                                                              'if none exist, finish with a summary explaining the missing submission.')
                        elif op == 'finish' and kind == 'meta':
                            response['repair_instruction'] = (
                                'Successor publication failed. This session remains open. '
                                'Repair the required successor code/submission, then finish again; '
                                'the same shared clock and API ledger continue.')
                operation = (request.get('tool_name') or op) if op == 'tool_error' else op
                failed_request = (state.get('last_action') or request) if op == 'tool_error' else request
                stop_reason = failures.observe(operation, response, request=failed_request if split else None)
                record = {'turn': turn, 'request': request, 'response': response,
                          'tool_call': self.tool_calls if op not in ('finish', 'tool_error') else None}
                trace.append(record)
                self.journal.add('agent_action', run_id=run_id, version=identity, **record)
                response, tool_metrics = tool_results.publish(
                    len(tool_results.records) + 1, request, response, stdout_path=stdout_path)
                prompt_context.observe_tool(request, response)
                self.journal.add('tool_result_displayed', run_id=run_id, version=identity, **tool_metrics)
                if stop_reason:
                    status, error = 'retry_limit', stop_reason
                    break
                if auto_submit:
                    status = 'finished'
                    summary = f'Host accepted {op} and closed {run_id} after checking the submitted change.'
                    self.journal.add('automatic_handoff', run_id=run_id, operation=op, agent_kind=kind)
                    break
                if handoff is not None:
                    status = 'finished'
                    self.journal.add('annotation_request_handoff', **handoff)
                    break
                if experiment_finished:
                    break
        except StageDeadlineReached as exc:
            status, error = 'stage_deadline', str(exc)
            failure = dict(category='deadline', scope='stage', expires=self.action_deadline)
        except HostIODeadline as exc:
            status, error, failure = self.io_failure(exc)
        except BudgetExceeded as exc:
            status = ('stage_deadline' if self.stage_deadline is not None
                      and self.remaining() <= 0 and (self.post_research or self.evaluation.remaining() > 0) else 'budget_exhausted')
            error = str(exc)
        except KeyboardInterrupt as exc:
            status, error = 'interrupted', str(exc)
            raise
        except APIRequestError as exc:
            status, error = self.deadline_status() or 'api_error', str(exc)
            failure = dict(category='infrastructure' if status == 'api_error' else 'deadline', operation='model_request',
                           retryable=exc.retryable, http_status=exc.http_status)
        except AgentProcessFailed as exc:
            status, error = 'failed', f'{type(exc).__name__}: {exc}'
            failure = dict(category='agent_process', operation='agent_step', retryable=False)
        except Exception as exc:
            status = 'failed'
            error = f'{type(exc).__name__}: {exc}'
        finally:
            self.finalizing = True
            if not self.post_research and status in ('finished', 'call_allocation', 'stage_deadline', 'retry_limit') and self.evaluation.remaining() <= 0:
                status = 'budget_exhausted'
                error = error or 'Shared solve deadline reached'
            if self.distillation and development is not None and status == 'stage_deadline':
                # Model/tool work has stopped and sandbox descendants have been reaped.
                # Use the saved checkout, without another model call or an Agent finish.
                # Only bounded host checks/publication run after the action deadline;
                # keep the expired stage clock intact for the record and checks' context.
                try:
                    summary = 'M-chain time limit reached; transfer the saved Agents and notes.'
                    publish_successors(summary, deadline=time.monotonic()+30, allow_empty_experience=True)
                    deadline_handoff = True
                    self.journal.add('chain_deadline_handoff', run_id=run_id, submitted=submitted)
                except Exception as exc:
                    status, error = 'failed', f'Deadline handoff validation failed: {type(exc).__name__}: {exc}'
                    failure = dict(category='handoff_validation', scope='stage')
                    self.journal.add('chain_deadline_handoff_failed', run_id=run_id, error=error)
            elif kind == 'meta' and not self.post_research and self.evaluation.remaining() > 0 and (
                    status in ('retry_limit', 'call_allocation', 'stage_deadline')
                    or (status == 'api_error' and failure['retryable'])
                    or (status == 'failed' and (failure or {}).get('category') == 'agent_process')):
                reason = error or 'Meta model-call limit reached'
                try:
                    plan = recover_meta(reason)
                    fallback = dict(source='host_fallback', reason=reason, original_status=status)
                    summary = plan['strategy'] if plan else 'Retain the last checked Task and continue the research.'
                    status, error = 'finished', None
                    self.journal.add('meta_fallback', run_id=run_id, reason=reason, submitted=submitted)
                except Exception as exc:
                    status, error = 'failed', f'Meta recovery failed: {type(exc).__name__}: {exc}'
                    self.journal.add('meta_fallback_failed', run_id=run_id, error=error)
            if kind == 'task':
                # Both handoff paths converge here, after the last Task model call.
                try:
                    if status == 'finished':
                        evaluate_submission()
                    elif (run_id == 'T00' and demo_hash and self.remaining() > 0
                          and (status in ('retry_limit', 'call_allocation')
                               or (status == 'api_error' and failure['retryable']))):
                        # Preserve a usable starting point when the first editor stalls.
                        fallback = dict(source='host_fallback', reason=error or 'Task call limit reached')
                        check_task_submission()
                        evaluate_submission()
                    elif model_diff is None and workspace.is_dir() and self.remaining() > 0:
                        # Keep the last attempted edit visible even if Task never handed off.
                        inspect_model()
                except HostIODeadline as exc:
                    status, error, failure = self.io_failure(exc)
                except Exception as exc:
                    # Persist the failed Task and its earlier valid artifacts so
                    # Meta can diagnose it. A snapshot failure must not escape
                    # finally and abort the entire research loop.
                    snapshot_error = f'{type(exc).__name__}: {exc}'
                    error = (error + '; ' if error else '') + 'Terminal snapshot failed: ' + snapshot_error
                    if status not in ('interrupted', 'budget_exhausted'):
                        status = 'failed'
                    self.journal.add('artifact_snapshot_failed', run_id=run_id, error=snapshot_error)
                if task_source is not None and task_source.exists():
                    try:
                        source_archive = self.store.archive_task_source(run_id, identity)
                    except Exception as exc:
                        source_archive_error = f'{type(exc).__name__}: {exc}'
                        self.journal.add('agent_source_archive_failed', run_id=run_id,
                                         source=str(task_source), error=source_archive_error)
            record = {'run_id': run_id, 'kind': kind, 'phase': phase,
                      'task_version': identity if kind == 'task' else submitted.get('task', {}).get('version'),
                      'meta_version': meta_version, 'executed_version': identity, 'status': status, 'error': error,
                      'failure': failure, 'handoff': handoff, 'fallback': fallback,
                      'baseline_source': baseline_source, 'failed_operations': failures.total,
                      'agent_source_archive': source_archive,
                      'agent_source_archive_error': source_archive_error,
                      'summary': summary, 'artifacts': artifacts, 'evaluations': evaluations, 'trace': trace,
                      'experiment_finished': experiment_finished,
                      'final_selection': getattr(self.evaluation, 'meta_selection', None),
                      'submitted': submitted, 'deadline_handoff': deadline_handoff,
                      'artifact_parent': artifact_parent, 'visible_history': visible,
                      'budget_before': cost_before, 'budget_after': self.client.budget.snapshot(),
                      'session_info': self.session_info,
                      'tool_calls': self.tool_calls, 'max_tool_calls': None,
                      'api_calls': calls, 'wall_seconds': time.monotonic() - begin}
            if split and kind == 'meta':
                record['round_plan'] = plan
            if kind == 'data':
                from rsi.memory import stage_cost
                if model_diff is None and before and self.remaining() > 0:
                    try:
                        inspect_model()
                    except (OSError, RuntimeError, ValueError, TimeoutError) as exc:
                        model_diff = dict(status='unavailable', error=str(exc)[:240])
                after = versions(workspace) if before else {}
                errors = [dict(turn=e['turn'], operation=e['request'].get('tool_name') or e['request']['op'],
                               message=str(e['response']['error'])[:400])
                          for e in trace if e['response'].get('error')]
                data_info = dict(stage=run_id, status=status, error=error, summary=str(summary or '')[:800],
                                 labels_added=selection.get('labels_added', 0), selection=selection,
                                 before=before, after=after, cost=stage_cost(record),
                                 pipeline_changed=bool(before and before['pipeline'] != after['pipeline']),
                                 model_diff=model_diff, tool_errors=errors[-5:],
                                 successful_writes=sum(e['request']['op'] in DATA_EDITS and
                                                       'sha256' in e['response'] for e in trace),
                                 operations=[e['request'].get('op') for e in trace])
                if selection:
                    try:
                        data_info['profile'] = profile(self.evaluation.evidence.pool)
                    except Exception as exc:
                        data_info['profile_error'] = str(exc)[:240]
                record['data_execution'] = data_info
            if kind == 'task':
                model_diff = model_diff or dict(status='unavailable', parent_artifact=artifact_parent,
                                               patch='', truncated=False)
                result = evaluations[-1] if evaluations else model_diff
                execution = execution_evidence(action, reference, result, required_action=repair.get('original_action'),
                                               original_parent=original_parent)
                execution['strategy_executed'] = execution['strategy_executed'] and status == 'finished'
                if split:
                    after = versions(workspace) if before else data_info.get('after', {})
                    initial = data_info.get('before', {})
                    data_info.update(after=after, agents=round_plan['agents'], task_skipped=skip_task,
                                     grouped_errors=result.get('grouped_errors', {}),
                                     feature_width=result.get('feature_width'),
                                     training_hash=result.get('training_audit', {}).get('authorized_training_sha256'),
                                     feature_version=result.get('feature_fingerprint'))
                    for part in ('pipeline', 'predictor'):
                        data_info[part + '_changed'] = bool(after and initial and after[part] != initial[part])
                    if data_info.get('status') not in ('skipped', 'baseline', 'finished'):
                        data_info['task_skipped'] = True
                        data_info['feature_version'] = (data_info.get('model_diff') or {}).get('feature_fingerprint')
                    data_info['features_changed'] = bool(reference.get('feature_fingerprint') and
                        result.get('feature_fingerprint') and reference['feature_fingerprint'] != result['feature_fingerprint'])
                    added = [line[1:].strip() for line in model_diff.get('patch', '').splitlines()
                             if line.startswith('+') and not line.startswith('+++') and line[1:].strip()
                             and not line[1:].strip().startswith('#')]
                    data_info['edit_summary'] = ' | '.join(added)[:420]
                    record['data_execution'] = data_info
                    history = self.store.records()
                    previous = self.candidate_table(history, {e['artifact'] for r in history
                        for e in r.get('evaluations', []) if e.get('valid_primary_score')})
                    record['score_card'] = evaluation_card(reference, result, previous)
                    record['round_plan'] = round_plan
                    write_json(base / 'data_report.json', data_info)
                record['model_diff'] = model_diff
                record['task_execution'] = execution
                record['task_trace'] = [
                    {'op': item['request'].get('tool_name', item['request']['op']),
                     'turn': item['turn'],
                     **{key: item['response'][key] for key in ('sha256', 'status') if key in item['response']},
                     **({'error': str(item['response']['error'])[:240]} if item['response'].get('error') else {})}
                    for item in trace]
                self.journal.add('task_execution', run_id=run_id, **execution)
                if execution['model_reused'] and run_id != 'T00':
                    self.journal.add('model_reused', run_id=run_id, **execution)
            if not self.post_research:
                report = failure_report(record)
                if report:
                    if kind == 'task' and report['needs_repair']:
                        apply_repair_limit(report, repair, self.store.records())
                        if split and report.get('replan'):
                            records = self.store.records()
                            eligible, _ = self.evaluation.selection_candidates(records)
                            choices = parents(self.candidate_table(records, eligible))
                            report.update(**choices, rollback_artifact=choices['best_valid_artifact'])
                    record['failure_report'] = report
                    self.journal.add('failure_recorded', **report)
            self.store.save_record(record)
            write_json(base / 'result.json', record)
            if self.memory and kind == 'meta' and not self.post_research:
                changes = []
                if plan and 'task' in submitted:
                    before = self.store.version(context['current_task'])[1]['files']
                    after = self.store.version(submitted['task']['version'])[1]['files']
                    changes = sorted(name for name in before.keys() | after.keys()
                                     if before.get(name) != after.get(name))
                self.memory.after_meta(record, plan, changes)
            if not self.post_research:
                try:
                    archive = publish_history(self.store.root, base, record)
                    self.journal.add('research_history_published', run_id=run_id, **archive)
                except Exception as exc:
                    # Preserve the completed scientific record and explicitly
                    # report any incomplete archive; never silently drop history.
                    self.journal.add('research_history_failed', run_id=run_id,
                                     error=f'{type(exc).__name__}: {exc}')
            self.journal.add('session_end', run_id=run_id, status=status, error=error, submitted=submitted,
                             failure=failure,
                             tool_calls=self.tool_calls, max_tool_calls=None, phase=phase,
                             budget=self.client.budget.snapshot())
        return record
