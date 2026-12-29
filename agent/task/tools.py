"""Minimal scientific task tools."""
from toolkit.bash import tool_info as bash_info
from toolkit.read_tool_result import tool_info as read_result_info
from toolkit.get_time import tool_info as time_info
from protocol import dispatch as dispatch_tool
from toolkit.evidence import tools as evidence_tools


def describe(context=None):
    annotation=(context or {}).get('annotation') or {}
    return [bash_info(), read_result_info(), time_info(), {
        'name': 'evaluate',
        'description': 'Fit saved model.py on acquired training records and evaluate unlabeled validation inputs in isolation. Returns the score, membership audit and a fitted artifact for Meta selection. Does not end the Task stage.',
        'input_schema': {'type': 'object', 'properties': {}, 'required': []},
    }] + (evidence_tools('task',annotation.get('protocol')) if annotation else [])


def dispatch(action, context=None):
    if (context or {}).get("annotation"):
        return dispatch_tool(action, describe(context))
    return dispatch_tool(action, describe())
