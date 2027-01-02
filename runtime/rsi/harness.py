"""Run published Agents and editable Task copies with a cumulative task budget."""
from __future__ import annotations

import os
import math
import platform
import signal
import subprocess
import sys
import time
from pathlib import Path

from rsi.api import APIClient, Budget, BudgetExceeded
from rsi.common import ROOT, Journal, digest, git_commit, write_json, record_path
from rsi.closing import Finalizer
from benchmarks.runtime import create_evaluation
from rsi.freeze import code_hashes
from rsi.history_view import evaluation_view
from benchmarks.naturebench_active.release import release
from rsi.providers import API_REQUEST_TIMEOUT_SECONDS
from rsi.reporting import token_report
from rsi.research import parents
from rsi.schedule import (research_budget, session_context, evolution_round_limit, meta_selection_seconds,
                          retire_stage_limits, final_inference_seconds)
from rsi.runtime import Session
from rsi.memory import ExperimentMemory
from rsi.store import Store
AGENTS = ROOT / 'agent'


def infrastructure():
    return code_hashes()


def task_context(data_dir):
    problem = Path(data_dir) / 'problem'
    return {name: (problem / name).read_text()[:40000]
            for name in ('README.md', 'data_description.md') if (problem / name).exists()}


def task_feedback(run):
    """The same host evidence is available to Meta when the memory banks are disabled."""
    return dict(stage=run['run_id'], score_card=run.get('score_card'), data_execution=run.get('data_execution'), summary=run['summary'], task_trace=run['task_trace'],
                task_execution=run['task_execution'], model_diff=run['model_diff'],
                evaluations=[evaluation_view(e) for e in run['evaluations']])


def summarize_rounds(runs, requested, eligible, review, fallbacks=None):
    """Session closure alone says nothing about score validity."""
    fallbacks = fallbacks or {}
    rounds = []
    by_id = {run['run_id']: run for run in runs}
    for index in range(requested):
        name = f'T{index:02d}'
        run = by_id.get(name, {})
        scores = [e['artifact'] for e in run.get('evaluations', [])
                  if e.get('valid_primary_score') and e.get('artifact') in eligible]
        state = run.get('status', 'not_started')
        reason = run.get('error')
        execution = run.get('task_execution', {})
        evaluated = execution.get('host_evaluation', False) and execution.get('artifact') in scores
        executed = execution.get('strategy_executed', False)
        if run and not (executed and evaluated):
            reason = reason or execution.get('error') or 'Missing strategy execution or valid host evaluation'
        if not scores:
            reason = reason or next((e['error'] for e in reversed(run.get('evaluations', []))
                                     if e.get('error')), 'No eligible validation score')
        prior_meta = f'M{index-1:02d}' if index else None
        used_fallback = name in fallbacks or prior_meta in fallbacks
        rounds.append(dict(run_id=name, session_status=state, valid_artifacts=scores,
                           passed=state == 'finished' and executed and evaluated, error=reason,
                           host_evaluation=evaluated, strategy_executed=executed,
                           model_reused=execution.get('model_reused', False),
                           task_execution=execution,
                           score_card=run.get('score_card'), baseline_source=run.get('baseline_source'), used_fallback=used_fallback))
    decision = review.get('decision') or {}
    selected = decision.get('artifact')
    selection_ok = (review.get('status') == 'finished' and
                    any(selected in row['valid_artifacts'] for row in rounds))
    missing = [row['run_id'] for row in rounds if not row['passed']]
    reused = [row['run_id'] for row in rounds if row['model_reused']]
    return dict(task_rounds=rounds, completed_task_runs=sum(row['passed'] for row in rounds),
                host_evaluation_rounds=sum(row['host_evaluation'] for row in rounds),
                reused_model_rounds=reused, reused_model_count=len(reused),
                autonomous_rounds=sum(row['passed'] and not row['used_fallback'] for row in rounds),
                fallback_count=len(fallbacks), fallback_stages=fallbacks,
                valid_rounds=sum(bool(row['valid_artifacts']) for row in rounds),
                attempted_task_runs=len(runs), valid_score_observed=any(row['valid_artifacts'] for row in rounds),
                all_rounds_valid=not missing, incomplete_rounds=missing, selection_valid=selection_ok)


def run_task(config, task_id, directory, client_factory=None, verify=True):
    config = {**config, 'task': task_id, 'rounds': evolution_round_limit(config)}
    config.setdefault('data_agent', True)
    retire_stage_limits(config)
    # Legacy configs cannot re-enable the removed post-hoc model reviewer.
    config.pop('judge', None)
    config.setdefault('api_max_retries', 3)
    config.setdefault('api_request_timeout_seconds', API_REQUEST_TIMEOUT_SECONDS)
    config.setdefault('meta_recovery_limit', 3)
    if type(config['meta_recovery_limit']) is not int or config['meta_recovery_limit'] < 1:
        raise ValueError('meta_recovery_limit must be a positive integer')
    if config.get('finalize_seconds', 0) != 0:
        raise ValueError('finalize_seconds was removed; final inference follows research closure')
    config.pop('finalize_seconds', None)
    config.pop('max_tool_calls', None)
    if task_id != 'MAT_05':
        raise ValueError('Expected MAT_05')
    gpu = config.get('gpu')
    cpu_only = gpu is None
    validation_only = True
    queue_limit = None
    config['meta_selection_seconds'] = meta_selection_seconds(config)
    if config.get('naturebench_active'):
        config['final_inference_seconds'] = final_inference_seconds(config)
    # Offline fixture clients may use temporary scratch directories.
    directory = (record_path(directory, area='runs') if verify or client_factory is None
                 else Path(directory).resolve())
    directory.mkdir(parents=True, exist_ok=False)
    journal = Journal(directory / 'events.jsonl')
    journal.add('workflow_start', task=task_id, mode=config['mode'])
    if config['mode'] not in ('fixed', 'coevolve'):
        raise ValueError('Explicit fixed/coevolve mode required')
    from rsi.providers import validate_model
    validate_model(config['model'])
    if os.path.realpath(sys.executable) != os.path.realpath(config['python']):
        raise ValueError('Launch using configured science Python')
    frozen = release(config, task_id) if verify else {'identity': 'offline-fixture', 'code': infrastructure()}
    write_json(directory / 'release.json', frozen)
    write_json(directory / 'config.json', {k: v for k, v in config.items() if k != 'credentials'})
    if config.get('naturebench_active'):
        from benchmarks.naturebench_active.timing import phase_plan
        write_json(directory/'workflow_plan.json',dict(
            research_wall_seconds=config['budget']['wall_seconds'],gpu_queue_limit_seconds=queue_limit,
            environment_preflight_limit_seconds=180,final_selection_limit_seconds=meta_selection_seconds(config),
            frozen_inference_limit_seconds=None if validation_only else final_inference_seconds(config),
            cpu_only=cpu_only,validation_only=validation_only,
            scientific_review='disabled',
            evaluation_phases=phase_plan(config.get('evaluation_phases')),
            native_scoring='disabled' if validation_only else 'Separate terminal job outside research; no outer wall-clock limit by default',
            native_scoring_limit_seconds=config.get('terminal_scoring_seconds'),
            estimated_complete_at=None,note='Limits are not completion estimates. The configured research budget excludes these terminal phases.'))
    budget = Budget(config['budget'], journal)
    store = Store(directory, journal, frozen['identity'])
    evaluation = None
    started = time.monotonic()
    status, error, verdict = 'completed', None, None
    research_started = None
    termination_requested = False
    runs = []
    fallbacks = {}
    failure_records = []
    repair_plan = None
    exhausted_strategies = []
    infrastructure_failures = []
    consecutive_meta_failures = 0
    split = False
    m0 = t0 = meta = task = session = context = memory = None
    prior = signal.getsignal(signal.SIGTERM)
    def interrupted(signum, frame):
        nonlocal termination_requested
        termination_requested = True
        if evaluation:
            evaluation.wall_deadline = time.monotonic()
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        raise KeyboardInterrupt('Terminated; preserve budget and records, do not restart this directory')
    signal.signal(signal.SIGTERM, interrupted)
    try:
        journal.add('device', gpu=gpu, sandbox_resources=config['sandbox_resources'])
        write_json(directory/'allocated_resources.json', dict(gpu=gpu, **config['sandbox_resources']))
        if config.get('naturebench_active') and verify:
            from benchmarks.naturebench_active.preflight import check_environment
            readiness=check_environment(task_id,config['naturebench_source_root'],directory/'preflight',
                python=config['python'],gpu=gpu,resources=config['sandbox_resources'])
            journal.add('environment_preflight_passed',seconds=readiness['preflight_seconds'],research_clock_started=False)
        data_dir = Path(config['data_root']) / task_id
        evaluation = create_evaluation(config, task_id, data_dir, directory, gpu, journal)
        if config.get('memory_mode', 'both') != 'off':
            memory = ExperimentMemory(directory, config, evaluation, journal)
        evaluation.start()
        research_started = time.monotonic()
        journal.add('research_start', wall_seconds=config['budget'].get('wall_seconds'),
                    solve_seconds=config['budget']['solve_seconds'])
        client = client_factory(budget, journal) if client_factory else APIClient(config['credentials'], config['model'], budget,
                     directory / 'calls', journal, config.get('max_output_tokens', 'model_max'),
                     request_timeout=config['api_request_timeout_seconds'],
                     max_retries=config['api_max_retries'],
                     stop_after_action=config.get('api_stop_after_action', False))
        session = Session(config, store, client, evaluation, gpu, journal, directory / 'sessions',
                          research_started=research_started, memory=memory)
        m0 = store.publish_seed('meta', rationale='Shared minimal generic M0')
        t0 = store.publish_seed('task', rationale='Shared minimal generic T0; no task-specific strategy')
        split = config['data_agent']
        data = store.publish_seed('data', rationale='MAT_05 Data Agent') if split else None
        meta, task = m0, t0
        context = {'task_id': task_id, 'task': task_context(data_dir),
                   'problem_path': str(evaluation.evidence.problem if hasattr(evaluation,'evidence') else data_dir/'problem'),
                   'research_budget': research_budget(config),
                   'interfaces': 'Agent entry.step(state, context, response) returns {state,request}. A request is one capability operation; llm returns {text}. Other operations return actual tool results. The host enforces permissions and budgets. Newly created tools and flows must use these capabilities. Scientific python runs separately; save files for persistence.'}
        if cpu_only:
            context['task']['local_execution'] = (
                'CPU only. This overrides generic CUDA references in the tools and fitting interface. '
                'Use the assigned CPU threads. NumPy, pandas, SciPy and scikit-learn are available. '
                'Use the available packages. Research ends after selection, before Test.')
        if hasattr(evaluation,'evidence'):
            context['annotation'] = evaluation.annotation_status()
        if split:
            context['data_agent'] = True
        for identity in ((m0, t0, data) if split else (m0, t0)):
            info = store.version(identity)[1]
            candidate = store.create(info['kind'], identity)
            session.check(candidate, context)
        artifact_parent = None
        exhausted_intents = []
        round_plan = dict(action='baseline', agents=[], label_budget=0)
        for index in range(config['rounds']):
            if evaluation.remaining() < 1:
                raise BudgetExceeded('Insufficient research time to start another Task')
            if index and hasattr(evaluation, 'prepare_next_task'):
                evaluation.prepare_next_task()
            if infrastructure() != frozen['code']:
                raise RuntimeError('Frozen infrastructure changed mid-experiment')
            if config['mode'] == 'fixed' and meta != m0:
                raise RuntimeError('Fixed Meta invariant violated')
            store.version(m0)
            task_context_for_round = {**context, 'repair_plan': repair_plan} if repair_plan else context
            if split:
                task_context_for_round = {**task_context_for_round, 'round_plan': round_plan}
                data_execution = dict(stage=f'D{index:02d}', status='skipped', labels_added=0)
                if 'data' in round_plan['agents']:
                    data_run = session.run('data', data, meta, f'D{index:02d}', task_context_for_round,
                                           config.get('data_calls'), artifact_parent,
                                           session_info=dict(kind='data', run_id=f'D{index:02d}', round_number=index+1))
                    data_execution = data_run['data_execution']
                task_context_for_round['data_execution'] = data_execution
                journal.add('round_route', run_id=f'T{index:02d}', **round_plan)
            task_run = session.run('task', task, meta, f'T{index:02d}', task_context_for_round,
                                    config.get('task_calls'), artifact_parent,
                                    session_info=session_context(config, 'task', index))
            runs.append(task_run)
            if task_run.get('failure_report'):
                failure_records.append(task_run['failure_report'])
            execution = task_run['task_execution']
            previous_repair = repair_plan
            if repair_plan:
                repair_plan['next_task'] = task_run['run_id']
                repair_plan['verified'] = execution['strategy_executed'] and execution['host_evaluation']
                journal.add('repair_result', **repair_plan)
                repair_plan = None
            report = task_run.get('failure_report') or {}
            if report.get('replan'):
                exhausted_strategies.extend(s for s in (report.get('abandoned_strategy'),
                                             previous_repair.get('strategy')) if s and s not in exhausted_strategies)
                if previous_repair.get('original_intent'):
                    exhausted_intents.append(dict(previous_repair['original_intent'],
                                                   exhausted_after=task_run['run_id'],
                                                   original_parent=previous_repair.get('original_parent'),
                                                   strategy=previous_repair.get('original_strategy')))
                journal.add('strategy_exhausted', **report)
                if not report['rollback_artifact']:
                    if memory:
                        memory.observe_task(task_run)
                    raise RuntimeError('Repair limit reached without a validated artifact to restore')
            if task_run.get('fallback'):
                fallbacks[task_run['run_id']] = task_run['fallback']
            if memory:
                memory.observe_task(task_run)
            failure = task_run.get('failure') or {}
            if failure.get('category') == 'infrastructure':
                infrastructure_failures.append(dict(run_id=task_run['run_id'], error=task_run['error'], **failure))
                if not failure['retryable']:
                    raise RuntimeError('Nonrecoverable Task API failure: ' + task_run['error'])
            if task_run['status'] == 'budget_exhausted':
                raise BudgetExceeded(task_run['error'] or 'Shared Task budget exhausted')
            data_handoff = (task_run.get('handoff') or {}).get('reason') == 'annotation_request'
            if index + 1 == config['rounds'] and not data_handoff:
                break
            if evaluation.remaining() < 1:
                raise BudgetExceeded('Insufficient research time before Meta handoff')
            allow_meta = config['mode'] == 'coevolve' and index + 2 < config['rounds']
            meta_context = {**context, 'current_task': task, 'current_meta': meta, 'initial_task': t0,
                            'mode': config['mode'], 'need_meta_successor': False,
                            'meta_evolution_allowed': allow_meta,
                            'next_task_call_allocation': config.get('task_calls')}
            if split:
                meta_context['exhausted_intents'] = list(exhausted_intents)
                meta_context['completed_plan'] = round_plan
                meta_context['labels_added'] = task_run['data_execution']['labels_added']
            if data_handoff:
                meta_context['task_handoff'] = task_run['handoff']
            if not memory:
                meta_context['task_feedback'] = task_feedback(task_run)
            if task_run.get('failure_report'):
                meta_context['failure_report'] = task_run['failure_report']
            if exhausted_strategies:
                meta_context['exhausted_strategies'] = list(exhausted_strategies)
            prior_plan = (memory.decision if memory else context.get('strategy')) or {}
            if previous_repair:
                meta_context['previous_repair'] = previous_repair
            meta_run = session.run('meta', meta, meta, f'M{index:02d}', meta_context,
                                  config.get('meta_calls'), allow_meta=allow_meta,
                                  session_info=session_context(config, 'meta', index,
                                                               data_request_handoff=data_handoff))
            if meta_run.get('fallback'):
                fallbacks[meta_run['run_id']] = meta_run['fallback']
            if meta_run.get('failure_report'):
                failure_records.append(meta_run['failure_report'])
            if meta_run['status'] == 'budget_exhausted':
                raise BudgetExceeded(meta_run['error'] or 'Shared Meta budget exhausted')
            submitted = meta_run['submitted']
            report = task_run.get('failure_report') or {}
            if report.get('needs_repair') and 'task' in submitted:
                decision = memory.decision if memory else meta_run.get('round_plan')
                original = previous_repair['original_strategy'] if previous_repair else prior_plan.get('strategy')
                repair_plan = dict(stage=task_run['run_id'], meta=meta_run['run_id'],
                                   attempt=report.get('repairs_attempted', 0) + 1,
                                   source='host_fallback' if meta_run.get('fallback') else 'meta',
                                   error=report['message'],
                                   original_action=execution['required_action'],
                                   original_parent=execution['original_parent'],
                                   original_strategy=original,
                                   original_intent=(previous_repair or {}).get('original_intent') or prior_plan.get('intent'),
                                   strategy=(decision or {}).get('strategy', meta_run.get('summary')))
                if split:
                    if previous_repair:
                        repair_plan['required_sections'] = previous_repair['required_sections']
                    else:
                        required = []
                        if 'task' in round_plan['agents']:
                            required.append('predictor')
                        if round_plan['action'] in ('features', 'pipeline') or (
                                round_plan['action'] == 'combined' and 'task' not in round_plan['agents']):
                            required.append('pipeline')
                        repair_plan['required_sections'] = required
                report['repair'] = repair_plan
                journal.add('repair_planned', **repair_plan)
            failure = meta_run.get('failure') or {}
            # Keep the provider outage limit even when the host supplied a successor.
            api_outage = failure.get('category') == 'infrastructure' and failure.get('retryable') is True
            if failure.get('category') == 'infrastructure':
                reason = meta_run['error'] or (meta_run.get('fallback') or {}).get('reason')
                infrastructure_failures.append(dict(run_id=meta_run['run_id'], error=reason, **failure))
            consecutive_meta_failures = consecutive_meta_failures + 1 if api_outage else 0
            if consecutive_meta_failures >= config['meta_recovery_limit']:
                raise RuntimeError(f'Infrastructure failure: {consecutive_meta_failures} consecutive Meta API failures')
            if 'task' not in submitted:
                raise RuntimeError('Meta did not submit the required Task successor: ' + str(meta_run['error'] or meta_run['status']))
            task, artifact_parent = submitted['task']['version'], submitted['task']['artifact_parent']
            if report.get('replan'):
                artifact_parent = ((meta_run.get('round_plan') or {}).get('parent_artifact')
                                   or report['rollback_artifact'])
                journal.add('strategy_rollback', after=task_run['run_id'], artifact=artifact_parent,
                            labels_rolled_back=False)
            if split:
                next_plan = (memory.decision if memory else meta_run.get('round_plan')) or {}
                if not next_plan.get('agents'):
                    next_plan = {**next_plan, 'action': 'repair' if repair_plan else 'model',
                                 'agents': (round_plan['agents'] or ['task']) if repair_plan else ['task'],
                                 'label_budget': (round_plan['label_budget'] if repair_plan
                                                  and not task_run['data_execution']['labels_added'] else 0)}
                round_plan = next_plan
            if not memory:
                context['strategy'] = round_plan if split else dict(stage=meta_run['run_id'], action='repair' if repair_plan else 'other',
                                           strategy=meta_run.get('summary'))
            if submitted['task'].get('decision') == 'retain':
                journal.add('task_retained', version=task, after_run=meta_run['run_id'],
                            reason=submitted['task'].get('reason', ''),
                            retention_kind=submitted['task'].get('source', 'agent_decision'),
                            artifact_parent=artifact_parent)
            if allow_meta:
                parent = meta
                meta = submitted.get('meta', {}).get('version', parent)
                if meta != parent:
                    journal.add('meta_handoff', parent=parent, successor=meta, after_run=meta_run['run_id'],
                                next_meta_session=f'M{index+1:02d}')
                else:
                    journal.add('meta_retained', version=meta, after_run=meta_run['run_id'],
                                reason=meta_run.get('summary'),
                                retention_kind=('agent_decision' if meta_run['status'] == 'finished'
                                                else meta_run['status']),
                                next_meta_session=f'M{index+1:02d}')
    except BudgetExceeded as exc:
        status, error = 'budget_exhausted', str(exc)
    except (Exception, KeyboardInterrupt) as exc:
        status, error = 'failed', f'{type(exc).__name__}: {exc}'
        if isinstance(exc, KeyboardInterrupt):
            termination_requested = True
    finally:
        closing = Finalizer(directory, journal)
        research_status = status
        summary = dict(status=status, error=error, task=task_id, mode=config['mode'],
                       research_status=research_status, budget=budget.snapshot(),
                       attempted_task_runs=len(runs), completed_task_runs=0, infrastructure_failures=infrastructure_failures)
        try:
            research_wall_seconds = time.monotonic() - research_started if research_started is not None else None
            effective_solve_seconds = closing.call('solve_time', lambda: evaluation.state.get_effective_elapsed()) if evaluation else None
            # The official pause total also carries returned infrastructure time; report them apart.
            infrastructure_research_seconds = getattr(evaluation, 'infrastructure_excluded_seconds', 0.0) if evaluation else None
            evaluation_paused_seconds = closing.call(
                'paused_time', lambda: evaluation.state.total_paused - infrastructure_research_seconds) if evaluation else None
            official_result = closing.call('evaluation_results', evaluation.results) if evaluation else None
            research_api_budget = budget.snapshot()
            annotation_status = (closing.call('annotation_status', evaluation.annotation_status)
                                 if evaluation and hasattr(evaluation, 'annotation_status') else None)
            closing.event('exploration_end', status=status, research_wall_seconds=research_wall_seconds,
                        effective_solve_seconds=effective_solve_seconds, budget=research_api_budget,
                        infrastructure_excluded_seconds=infrastructure_research_seconds,
                        annotation_status=annotation_status)
            # Close scientific scoring before the read-only Meta review. Its clock
            # is separate; no research deadline, ledger or artifact is reset.
            if session:
                session.close_research()
            closed = evaluation is None or closing.call('evaluation_close', evaluation.close, False) is not False
            selection_run = None
            no_submission = None
            selection_wall_seconds = 0
            selection_budget_before = budget.snapshot()
            eligible = evaluation.selection_candidates(runs)[0] if evaluation and runs else {}
            ready = (session and context and runs and hasattr(evaluation, 'evidence')
                     and closed and not termination_requested and not closing.interrupted)
            if ready and not eligible:
                no_submission = 'No eligible model passed validation. See the recorded Task evaluation errors.'
                session.finish_without_submission(no_submission, meta, 'M-final', 'final_selection')
                if memory:
                    memory.save_fallback_note('M-final')
            elif ready:
                selection_started = time.monotonic()
                closing.event('meta_final_review_start', outside_research_budget=True,
                            seconds=config['meta_selection_seconds'], read_only=True)
                try:
                    closing_context = {**context, 'current_task': task, 'current_meta': meta,
                        'initial_task': t0, 'mode': config['mode'], 'final_selection_only': True,
                        'meta_evolution_allowed': False, 'need_meta_successor': False}
                    if not memory or not memory.pending:
                        closing_context['task_feedback'] = task_feedback(runs[-1])
                    if len(eligible) > 1:
                        selection_run = session.run('meta', meta, meta, 'M-final', closing_context,
                                                    config.get('meta_calls'), allow_meta=False)
                except (Exception, KeyboardInterrupt) as exc:
                    closing.event('meta_final_review_failed', error=f'{type(exc).__name__}: {exc}')
                    if isinstance(exc, KeyboardInterrupt):
                        termination_requested = True
                        status, error = 'failed', 'Interrupted during final Meta selection'
                if (not termination_requested and not closing.interrupted and
                        (not selection_run or selection_run['status'] != 'finished'
                         or not getattr(evaluation, 'meta_selection', None))):
                    if len(eligible) > 1:
                        fallbacks['M-final'] = dict(source='host_fallback',
                            reason=(selection_run or {}).get('error') or 'Meta did not complete selection')
                    selection_run = closing.call('verified_host_selection',
                        lambda: session.host_selection(runs, meta, selection_run), selection_run)
                elif memory and memory.pending and not any(
                        e['request'].get('op') == 'finish_experiment' and 'memory' in e['request']
                        and not e['response'].get('error') for e in (selection_run or {}).get('trace', [])):
                    memory.save_fallback_note('M-final', source='host_evidence')
                selection_wall_seconds = time.monotonic() - selection_started
                closing.event('meta_final_review_end', wall_seconds=selection_wall_seconds,
                            status=selection_run['status'] if selection_run else 'failed',
                            selection=getattr(evaluation, 'meta_selection', None))
            selection_budget_after = budget.snapshot()
            final_test = None
            closing.event('final_test_skipped', reason='validation_only')
            verdict = {'status': 'disabled', 'is_valid': None,
                       'reason': 'Independent scientific validity review is not performed.'}
            summary = {'status': status, 'error': error, 'mode': config['mode'], 'task': task_id,
                       'infrastructure_failures': infrastructure_failures, 'research_status': research_status,
                       'm0': m0, 't0': t0, 'final_meta': meta, 'final_task': task,
                       'requested_task_runs': config['rounds'], 'budget': budget.snapshot(), 'judge': verdict,
                       'official_result': official_result, 'gpu': gpu,
                       'final_test': final_test, 'cpu_only': cpu_only, 'validation_only': validation_only,
                       'research_api_budget': research_api_budget,
                       'annotation_status': annotation_status,
                       'meta_selection_wall_seconds': selection_wall_seconds,
                       'meta_selection': {
                           'status': selection_run['status'] if selection_run else
                                     ('no_submission' if no_submission else 'not_completed'),
                           'error': selection_run['error'] if selection_run else no_submission,
                           'decision': getattr(evaluation, 'meta_selection', None),
                           'review_status': (selection_run or {}).get('review_status'),
                           'review_error': (selection_run or {}).get('review_error'),
                           'api_usage': {k: selection_budget_after[k] - selection_budget_before[k]
                                         for k in ('calls', 'charged_tokens', 'reported_prompt_tokens',
                                                   'reported_completion_tokens', 'unknown_usage_calls')}},
                       'wall_seconds': time.monotonic() - started,
                       'research_wall_seconds': research_wall_seconds, 'judge_wall_seconds': 0,
                       'result_policy': 'native_metrics_without_judge_v1',
                       'effective_solve_seconds': effective_solve_seconds,
                       'evaluation_paused_seconds': evaluation_paused_seconds,
                       'infrastructure_excluded_seconds': infrastructure_research_seconds,
                       'infrastructure_time': evaluation.infrastructure_time()
                                              if hasattr(evaluation, 'infrastructure_time') else None,
                       'release': frozen['identity'], 'restart_policy': 'Refuse existing directory. A retry must continue the same live process and cumulative ledger; no implicit reset.'}
            summary['benchmark_protocol'] = 'naturebench-active'
            summary['failure_records'] = failure_records
            summary['exhausted_strategies'] = [r['stage'] for r in failure_records if r.get('replan')]
            summary['recovered_rounds'] = sum(r.get('repair', {}).get('verified', False) for r in failure_records)
            if split:
                summary.update(parents(session.candidate_table(runs, eligible)) if session else parents([]))
            summary.update(summarize_rounds(runs, config['rounds'], eligible, summary['meta_selection'], fallbacks))
            if status == 'completed' and not (summary['all_rounds_valid'] and summary['selection_valid']):
                summary['status'] = 'incomplete'
                reasons = []
                if summary['incomplete_rounds']:
                    reasons.append('Missing valid host evaluations or strategy evidence: ' + ', '.join(summary['incomplete_rounds']))
                if not summary['selection_valid']:
                    reasons.append('Missing verified final selection')
                summary['error'] = '. '.join(reasons)
            if memory:
                summary['memory'] = closing.call('memory_finalize', lambda: memory.finish(selection_run),
                                                 memory.info())
        except (Exception, KeyboardInterrupt) as exc:
            closing.failed('finalization', exc)
        finally:
            try:
                closing.call('token_report', lambda: token_report(directory))
                closing.event('experiment_end', **closing.update(summary))
                closing.save(summary)
            finally:
                signal.signal(signal.SIGTERM, prior)
    return summary
