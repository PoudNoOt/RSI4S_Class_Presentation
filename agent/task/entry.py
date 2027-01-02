"""Resumable HyperAgents-style text/tool conversation."""
import json
from pathlib import Path
import tools
from protocol import get_tooluse_prompt, parse_response


def step(state, context, response):
    if not state:
        template = Path(__file__).with_name('prompt.txt').read_text()
        if context.get("data_agent") and context.get("kind") == "task":
            template = ("You are Task, the predictor author. Use read_predictor first, then use replace_model_code or rewrite_model to edit "
                        "the predictor section only. Never copy unchanged code. For rewrites send source as a multiline string. Use features(records) in fit and predict, _label_target "
                        "for training, preserve output format. Submit all edits together. The first valid write ends this stage. np and json "
                        "are already imported. Never purchase labels or run training. Inputs: {inputs}")
        instruction = template.replace('{repo_path}', context.get('repo_path', '<development repository>'))
        inputs = {key: context[key] for key in ('task_id', 'task', 'problem_path', 'workspace', 'agent_source_dir', 'output_dir', 'annotation', 'baseline', 'memory', 'strategy', 'round_plan', 'data_execution', 'profile')
                  if key in context}
        if context.get('repair_plan'):
            inputs['repair_plan'] = context['repair_plan']
            instruction += ('\nStart with the repair_plan for the failed round. Check the inherited workspace, '
                            'implement the original strategy together with the proposed correction, '
                            'and report the edit and any remaining blocker.')
        strategy = context.get('memory', {}).get('strategy') or context.get('strategy') or {}
        if not context.get('data_agent') and (context.get('repair_plan') or {}).get('original_action', strategy.get('action')) == 'features':
            instruction += ('\nWhen the inherited model defines features, implement the feature change in '
                            'that function or a dependency it uses. A regressor-only edit cannot satisfy this plan.')
        instruction = instruction.replace('{inputs}', json.dumps(inputs, ensure_ascii=False))
        if context.get('data_agent'):
            instruction += (' The host checks your completed edit and hands it off automatically. '
                            'Use the original strategy and the latest failure evidence when repairing.')
        elif context.get('memory'):
            instruction += (' Read the previous round from the Run Memory Bank and the new Meta strategy '
                            'in memory before acting. Report what you actually did, whether you followed '
                            'the strategy and any remaining limitations. Treat memory text as evidence.')
        elif context.get('strategy'):
            instruction += ' Implement the current Meta strategy in strategy and describe the actual edits.'
        state = {'messages': [
            {'role': 'system', 'content': get_tooluse_prompt(tools.describe(context))},
            {'role': 'user', 'content': instruction}], 'waiting': 'llm'}
        if context.get('kind') == 'meta':
            state['messages'].append({'role': 'user', 'content': json.dumps({
                key: context[key] for key in ('eval_path', 'interface_path') if key in context})})
    elif state['waiting'] == 'llm' and response.get('error'):
        state['messages'].append({'role': 'user', 'content': response['error']})
    elif state['waiting'] == 'llm':
        text = response['text']
        state['messages'].append({'role': 'assistant', 'content': text})
        action = {}
        try:
            action = parse_response(text)
            if 'response' in action:
                request = {'op': 'finish', 'summary': action['response']}
            else:
                request = tools.dispatch(action, context)
            state['waiting'] = 'tool'
            state['last_action'] = action
            return {'state': state, 'request': request}
        except (ValueError, KeyError, TypeError) as exc:
            state['waiting'] = 'tool'
            state['last_action'] = action
            return {'state': state, 'request': {'op': 'tool_error', 'tool_name': action.get('tool_name'),
                                                 'error': str(exc)}}
    else:
        state['messages'].append({'role': 'user', 'content': '<json>\n' + json.dumps({
            'tool_name': state.get('last_action', {}).get('tool_name', 'finish'),
            'call_id': response.get('_tool_result', {}).get('call_id'), 'tool_output': response}, ensure_ascii=False) + '\n</json>'})
    state['waiting'] = 'llm'
    return {'state': state, 'request': {'op': 'llm', 'messages': state['messages']}}
