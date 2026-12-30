"""Bound repeat failures without counting successful model requests as progress."""
from rsi.memory_policy import error_key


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

    def observe(self, operation, response):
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
            return None

        self.total += 1
        key = (operation, error_key(str(error)))
        self.consecutive = self.consecutive + 1 if key == self.last else 1
        self.last = key
        if self.consecutive == 2:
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
