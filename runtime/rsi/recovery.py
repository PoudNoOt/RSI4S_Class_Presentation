"""Bound repeated failures and carry concise evidence to the next research stage."""
import re

from rsi.memory_policy import error_key

MAX_STRATEGY_REPAIRS = 2


def check_new_strategy(fields, exhausted):
    """Reject exact repeats even when the plan has a different action label."""
    def key(text):
        return " ".join(text.casefold().split()).rstrip(".。")

    strategy = fields.get("strategy")
    if isinstance(strategy, str) and any(key(strategy) == key(old) for old in exhausted if old):
        raise ValueError("This strategy exhausted its repairs. Choose a different experiment.")


def apply_repair_limit(report, repair, records):
    """End this chain after its second failed repair, before saving the round."""
    attempt = repair.get("attempt", 0)
    report.update(repairs_attempted=attempt, repair_limit=MAX_STRATEGY_REPAIRS)
    if attempt < MAX_STRATEGY_REPAIRS:
        return
    valid = [e["artifact"] for r in records if r["kind"] == "task" and r["status"] == "finished"
             and r.get("task_execution", {}).get("strategy_executed")
             for e in r["evaluations"] if e.get("valid_primary_score")]
    report.update(needs_repair=False, replan=True, rollback_artifact=valid[-1] if valid else None,
                  abandoned_strategy=repair.get("original_strategy"),
                  abandoned_action=repair.get("original_action"))


MASK_ERROR = 'only integer scalar arrays can be converted to a scalar index'


def failure_report(record):
    """Summarize one stage using host results. Keep raw logs in the original record."""
    failed = [e for e in record['evaluations'] if not e.get('valid_primary_score')]
    scored = any(e.get('valid_primary_score') for e in record['evaluations'])
    task = record['kind'] == 'task'
    status = record['status']
    fallback = record.get('fallback') or {}
    execution = record.get('task_execution', {})
    needs_repair = task and (not scored or status != 'finished' or not execution.get('strategy_executed', True))
    if not needs_repair and not failed and not fallback and status == 'finished':
        return None
    failure = record.get('failure') or {}
    last = failed[-1] if failed else {}
    operation = failure.get('operation') or ('evaluate' if failed else record['kind'])
    message = record.get('error') or last.get('error') or fallback.get('reason') or execution.get('error')
    if task and status == 'retry_limit' and record['trace']:
        event = record['trace'][-1]
        if event['request']['op'] in ('finish', 'request_labels') and event['response'].get('error'):
            operation, message = event['request']['op'], event['response']['error']
    data = record.get('data_execution') or {}
    if task and data.get('status') not in (None, 'finished', 'baseline', 'skipped'):
        cause = (data.get('tool_errors') or [{}])[-1]
        operation = cause.get('operation', 'data')
        reason = data.get('error') or data['status']
        message = f"{data['stage']} {reason}. {operation}: {cause.get('message', 'No handoff')}"
    elif task and not scored and not failed and status in ('retry_limit', 'call_allocation', 'stage_deadline'):
        for event in reversed(record['trace']):
            if event['response'].get('error'):
                operation = event['request'].get('tool_name') or event['request']['op']
                message = f"{status}. {operation}: {event['response']['error']}"
                break
    if not message:
        for event in reversed(record['trace']):
            result = event['response']
            if result.get('error') or result.get('returncode'):
                operation = event['request']['op']
                message = result.get('error') or f"Exit status {result['returncode']}"
                break
    if not message:
        message = 'No valid evaluation' if task else 'No accepted successor'
    # Prefer the exception line to the launcher traceback and paths.
    lines = [line.strip() for line in str(message).splitlines() if line.strip()]
    detail = next((line for line in reversed(lines) if re.match(r'\w+(?:Error|Exception):', line)), None)
    detail = detail or (lines[0] if lines else 'No diagnostic available')
    return dict(stage=record['run_id'], status=status, operation=operation,
                failure_type='evaluation' if failed else 'execution',
                message=detail[:320], failed_attempts=len(failed), artifact=last.get('artifact'),
                needs_repair=needs_repair, source_record=f"records/{record['run_id']}.json")


def repair_hint(operation, error, kind):
    if 'write_run_memory before' in error:
        return ('Call write_run_memory with problem, action, change, model, features, finding and adoption. '
                'Omit artifact and next_problem. Wait for status=saved before calling plan_next.')
    if operation == 'write_run_memory':
        return ('Omit artifact and next_problem. Use action="repair" for a missing model and '
                'adoption="unknown" if no strategy was tested. Describe only observed outcomes.')
    if operation == 'plan_next':
        return ('Omit memory_id. Use shared_memory_id only for a returned shared match. '
                'For a missing baseline use action="repair" and expected="unknown".')
    if operation == 'select_validation':
        return 'Use acquired sample IDs from samples.sqlite. The T00 validation set is already registered.'
    if kind == 'data':
        return ('Read the pipeline and apply an exact old/new edit within the Data section. '
                'Use select_samples only for an authorized, unspent batch.')
    if kind == 'task':
        return ('Inspect the current source with read_model and implement the Meta strategy with write_model. '
                'Save fit(task, records) and predict(model, records), then finish. The host runs the model.')
    return 'Correct the reported error before retrying. Keep the request within the current tool schema.'


class StageFailures:
    """Track Agent parsing failures and host tool rejections within one stage."""

    def __init__(self, kind, baseline=False):
        self.kind = kind
        self.baseline = baseline
        self.total = 0
        self.consecutive = 0
        self.last = None
        self.baseline_failures = 0

    def observe(self, operation, response):
        error = response.get('error')
        if not error and response.get('returncode'):
            error = response.get('reason') or f"exit status {response['returncode']}"
        if not error:
            self.last = None
            self.consecutive = 0
            return None

        self.total += 1
        key = (operation, error_key(str(error)))
        self.consecutive = self.consecutive + 1 if key == self.last else 1
        self.last = key
        if self.consecutive == 2:
            response['repair_instruction'] = repair_hint(operation, str(error), self.kind)
        if self.baseline and operation in ('write_model', 'tool_error'):
            self.baseline_failures += 1
            if self.baseline_failures >= 2:
                return 'Two failed baseline writes or tool requests'
        if self.consecutive >= 3:
            return f'Three consecutive failures in {operation}'
        if self.total >= 5:
            return 'Five failures in the current stage'
        return None
