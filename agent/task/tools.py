"""Minimal scientific task tools."""
from toolkit.bash import tool_info as bash_info
from toolkit.read_tool_result import tool_info as read_result_info
from toolkit.get_time import tool_info as time_info
from protocol import dispatch as dispatch_tool
from toolkit.evidence import tools as evidence_tools


def describe(context=None):
    annotation=(context or {}).get('annotation') or {}
    evidence = evidence_tools('task', annotation.get('protocol')) if annotation else []
    if (context or {}).get('baseline'):
        evidence = [tool for tool in evidence if tool['name'] != 'select_validation']
    return [bash_info(), read_result_info(), time_info(), {
        'name': 'write_model',
        'description': ('Save model.py in the workspace root after syntax and entry point checks. '
                        'Use one source line per JSON string, retaining indentation. '
                        'For example, the first lines can be ["import numpy as np", "", '
                        '"def fit(task, records):", "    targets = []"]. '
                        'Provide the full implementation and call evaluate after a successful write.'),
        'input_schema': {'type': 'object', 'properties': {
            'source_lines': {'type': 'array', 'items': {'type': 'string'}}}, 'required': ['source_lines']},
    }, {
        'name': 'evaluate',
        'description': 'Required each round after executing the current strategy. Fit model.py on acquired training records and validate on unlabeled inputs. Returns the score, audit and artifact. Call again after a change to model.py or the validation cohort.',
        'input_schema': {'type': 'object', 'properties': {}, 'required': []},
    }] + evidence


def dispatch(action, context=None):
    if (context or {}).get("annotation"):
        return dispatch_tool(action, describe(context))
    return dispatch_tool(action, describe())
