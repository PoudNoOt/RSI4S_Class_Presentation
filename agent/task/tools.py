"""Minimal scientific task tools."""
from toolkit.read_tool_result import tool_info as read_result_info
from toolkit.get_time import tool_info as time_info
from protocol import dispatch as dispatch_tool
from toolkit.evidence import tools as evidence_tools


def describe(context=None):
    if (context or {}).get('data_agent'):
        from toolkit.sections import source_tools
        return [read_result_info(), time_info(), *source_tools('task')]
    annotation=(context or {}).get('annotation') or {}
    evidence = evidence_tools('task', annotation.get('protocol')) if annotation else []
    if (context or {}).get('baseline'):
        evidence = [tool for tool in evidence if tool['name'] != 'select_validation']
    return [read_result_info(), time_info(), {
        'name': 'read_model',
        'description': ('Read the current model.py without running it. Use next_offset for subsequent pages. '
                        'If the workspace is empty, use write_model to create the file.'),
        'input_schema': {'type': 'object', 'properties': {
            'offset': {'type': 'integer'}, 'limit': {'type': 'integer'}}, 'required': []},
    }, {
        'name': 'write_model',
        'description': ('Save model.py in the workspace root after syntax and entry point checks. '
                        'Use one source line per JSON string, retaining indentation. '
                        'For example, the first lines can be ["import numpy as np", "", '
                        '"def fit(task, records):", "    targets = []"]. '
                        'Provide the full implementation. After saving, describe your actual edits and finish. '
                        'The host runs training and validation at handoff.'),
        'input_schema': {'type': 'object', 'properties': {
            'source_lines': {'type': 'array', 'items': {'type': 'string'}}}, 'required': ['source_lines']},
    }] + evidence


def dispatch(action, context=None):
    if (context or {}).get("annotation"):
        return dispatch_tool(action, describe(context))
    return dispatch_tool(action, describe())
