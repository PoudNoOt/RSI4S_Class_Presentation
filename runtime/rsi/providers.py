"""Explicit provider contracts; credentials stay outside persisted study records."""
from copy import deepcopy
import json
from pathlib import Path
DEEPSEEK_API_SOURCE = 'https://api-docs.deepseek.com/guides/thinking_mode/'
COMPLETE_HISTORY_MAX_OUTPUT = 16384
TRANSPORT_PROTOCOL = 'transport_v2'
TOKEN_STALL_SECONDS = 180
API_REQUEST_TIMEOUT_SECONDS = 600
_API_CONTRACTS = {
    'deepseek-flash': dict(
        output_parameter='max_tokens', request_options=dict(thinking=dict(type='enabled')),
        source=DEEPSEEK_API_SOURCE, built_in_web_search='no search tools or options requested'),
}
SUPPORTED_MODELS = ('deepseek-flash', 'Qwen/Qwen3-8B')
_DOCUMENTED_LIMITS = {}

def validate_model(model):
    if model not in SUPPORTED_MODELS:
        raise ValueError('Unsupported experiment model: choose ' + ', '.join(SUPPORTED_MODELS))


def generation_settings(model):
    validate_model(model)
    if model == 'Qwen/Qwen3-8B':
        raise ValueError('Use the local Qwen client for this model')
    settings = dict(**deepcopy(_API_CONTRACTS[model]),
                sampling_parameters={} if _API_CONTRACTS[model].get('provider_controls_sampling') else dict(temperature=0),
                stream=True, stream_options=dict(include_usage=True),
                transport_protocol=TRANSPORT_PROTOCOL, token_stall_seconds=TOKEN_STALL_SECONDS,
                request_timeout_seconds=API_REQUEST_TIMEOUT_SECONDS,
                complete_history_max_output=COMPLETE_HISTORY_MAX_OUTPUT,
                complete_history_thinking='enabled', reasoning_effort='provider_default',
                thinking_budget='provider_default',
                context_policy='Replay role/content only; do not replay reasoning_content')
    return settings


def provider_error_block(settings, status, message):
    """Name a contract-declared provider refusal delivered as an error (HTTP status and message), else None.

    Only declared forms are retried; every other provider error keeps its HTTP classification."""
    for rule in settings.get('blocked_errors') or ():
        if status in rule['http_status'] and isinstance(message, str) and any(m in message for m in rule['messages']):
            return rule['name']
    return None


def provider_block(settings, content):
    """Name a contract-declared provider safety refusal delivered as answer text, else None."""
    rule = settings.get('blocked_response')
    if rule and isinstance(content, str) and content.lstrip().startswith(rule['content_prefixes']):
        return 'blocked_content_text'
    return None


def agent_wire_messages(messages, settings, role, purpose):
    return messages


def documented_limits(model):
    value = _DOCUMENTED_LIMITS.get(model)
    if value is None:
        return None
    return dict(model=model, **deepcopy(value),
                resolution='Official model specification; model-list metadata lacks capacity fields')


def load_credentials(path):
    path = Path(path)
    value = json.loads(path.read_text())
    return value['api_key'], value['base_url']
