"""Bound repeated failures and carry concise evidence to the next research stage."""
import re

from rsi.memory_policy import error_key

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
    if kind == 'task' and operation in ('finish', 'request_labels'):
        return 'Follow the current Meta strategy and call evaluate before handing off. Check the error above.'
    if operation == 'evaluate' and MASK_ERROR in error:
        return ('The spectrum fields are JSON lists. Convert both xs and ys with np.asarray(..., dtype=float) '
                'before using ys[(np.abs(xs) > 300) & (np.abs(xs) < 450)]. '
                'Save the corrected source with write_model and call evaluate on the real training records.')
    if kind == 'task' and operation in ('write_model', 'bash', 'evaluate', 'tool_error'):
        return ('Call write_model with source_lines, one JSON string per source line. '
                'Define fit(task, records) and predict(model, records), then call evaluate.')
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
        self.last_command = None
        self.command_streak = 0

    def repeated_command(self, operation, response, request):
        # Ignore changing log paths, timers and process IDs. A shell may return
        # zero even when a program printed an exception or did no useful work.
        if self.kind != 'task' or operation in ('get_time', 'read_tool_result'):
            return False
        if operation not in ('bash', 'python') or not request or request.get('op') != operation:
            self.last_command = None
            self.command_streak = 0
            return False
        key = (operation, request.get('command', request.get('code')),
               response.get('returncode'), response.get('stdout'))
        self.command_streak = self.command_streak + 1 if key == self.last_command else 1
        self.last_command = key
        if self.command_streak == 2:
            response['repair_instruction'] = ('This command returned the same result twice. Stop repeating it. '
                                              'Use the evaluation traceback to repair model.py with write_model, '
                                              'then call evaluate. Do not fit an empty list.')
        return self.command_streak >= 3

    def observe(self, operation, response, request=None):
        repeated = self.repeated_command(operation, response, request)
        error = response.get('error')
        if not error and response.get('returncode'):
            error = response.get('reason') or f"exit status {response['returncode']}"
        if not error and operation == 'evaluate' and not response.get('valid_primary_score'):
            error = 'No valid validation score'
        if not error:
            self.last = None
            self.consecutive = 0
            if operation == 'evaluate':
                self.baseline = False
            if repeated:
                return f'Three identical {operation} commands with unchanged output'
            return None

        self.total += 1
        key = (operation, error_key(str(error)))
        self.consecutive = self.consecutive + 1 if key == self.last else 1
        self.last = key
        if self.consecutive == 2 or (operation == 'evaluate' and MASK_ERROR in str(error)):
            response['repair_instruction'] = repair_hint(operation, str(error), self.kind)
        if self.baseline and operation in ('write_model', 'bash', 'evaluate', 'tool_error'):
            self.baseline_failures += 1
            if self.needs_example:
                return 'Two failed baseline writes or evaluations'
        if self.consecutive >= 3:
            return f'Three consecutive failures in {operation}'
        if self.total >= 5:
            return 'Five failures in the current stage'
        return None

    @property
    def needs_example(self):
        return self.baseline and self.baseline_failures >= 2
