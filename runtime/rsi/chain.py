from __future__ import annotations
import hashlib
import json
import os
import re
import shutil
import tempfile
import time
from pathlib import Path

from rsi.common import encoded, record_path, write_json
from rsi.sandbox import assert_plain_tree
from rsi.store import hashes, seal

FORMAT = 1
SCHEDULING_POLICY = 'chain_sequential_v1'
HANDOFF = 'chain_handoff'
EXPERIENCE = 'research_experience.md'
DISTILLATION_RUN = 'M-chain'
DISTILLATION_SECONDS = 1800
EXPERIENCE_CHARS = 20000
BUNDLE_BYTES = 256 * 1024
SOURCE_SUFFIXES = ('.py', '.txt', '.json', '.md')

DISTILLATION_TIMING = (
    'CHAIN DISTILLATION. Research for this task has closed and its final artifact selection is complete; '
    'this session cannot change either. A later, different scientific task in the same task chain starts '
    'from the Task and Meta Agents submitted here and receives repo/research_experience.md as inherited '
    'notes. Nothing else crosses the task boundary: no scientific artifacts, data, labels, histories or '
    'scores. Keep this handoff lightweight: preserve working Agents and reusable capabilities by default. '
    'Check the latest completed Task source archive for useful self-edits missing from repo/task. '
    'Make minimal changes to remove obvious task dependencies, such as fixed data paths, sample IDs, '
    'label lists and old output requirements. Keep useful domain tools; read task requirements from '
    'the next task\'s context. Do not redesign the Agents or plan the next scientific solution. '
    'Read the current checkout and latest Task summary first, then only the history needed to resolve '
    'a concrete uncertainty. When self-evolution is enabled, you may modify Meta code, prompts, tools '
    'and control flow as needed, including distill_prompt.txt. Focus on evidence-backed, reusable '
    'improvements and removal of task dependencies. Keep concise, general research notes; merge or correct them only '
    'where supported by evidence. Neither Agent source nor inherited notes need to change just to '
    'demonstrate progress. An explicit finish requires nonempty experience notes. Never copy data values, '
    'labels, sequences, sample identifiers or held-out Test information into the notes or Agents. '
    'repo/task is required; repo/meta may change only when Meta self-evolution is enabled. Scientific '
    'artifact_parent must stay null. Tools: bash and editor in the development checkout, read-only history '
    'and get_time; no training, evaluation, data fetching, label queries or final selection. A final response '
    'checks and seals the handoff; failed checks return as tool feedback for repair. At the time limit, '
    'the host stops model/tool work and automatically transfers the saved checkout and notes after '
    'bounded validation, without waiting for a final response or further model calls. Timeout alone '
    'is not a failure and does not block the next task. Save useful changes as you work; empty notes '
    'are allowed only for this deadline transfer. Other failures, including invalid saved sources, '
    'stop the chain without reverting to old Agents or notes. '
    'Call get_time with no arguments at the start, periodically while reading or editing, and before '
    'submitting. Use stage_elapsed_seconds and stage_remaining_seconds for this session; '
    'remaining_solve_seconds is zero because research has closed. Leave time for submission checks '
    'and repairs, and finish early when ready. This session has its own time limit after research '
    'and before frozen Test inference; API usage stays '
    'in the same cumulative ledger. Test is never feedback.'
)


def _fail_unless(condition, message):
    if not condition:
        raise ValueError(message)


def sha256_text(text):
    return hashlib.sha256(text.encode()).hexdigest()


def check_experience(text, *, required=True):
    _fail_unless(isinstance(text, str) and '\0' not in text, 'research_experience.md must be UTF-8 text')
    _fail_unless(len(text) <= EXPERIENCE_CHARS,
                 f'research_experience.md is limited to {EXPERIENCE_CHARS} characters; '
                 'merge and condense the notes instead of appending')
    _fail_unless(not required or text.strip(),
                 'Write general research experience in repo/research_experience.md before finishing')
    return text


def check_bundle(source):
    """Handoff bundles stay source/text sized; task data and payloads do not travel."""
    source = Path(source)
    files = hashes(source)
    total = 0
    for name in files:
        path = source / name
        size = path.stat().st_size
        _fail_unless(path.suffix in SOURCE_SUFFIXES and size <= 150000,
                     'Chain handoff Agents contain source/text files only, max 150000 bytes per file: ' + name)
        path.read_text()  # Reject non-UTF-8 payloads.
        total += size
    _fail_unless(total <= BUNDLE_BYTES,
                 f'Each chain handoff Agent is limited to {BUNDLE_BYTES} bytes of source text '
                 f'({total} found); remove task-specific data, ID lists, logs and cached results')
    return files


def render_experience(experience):
    """Host-rendered block shared by every research session of the inheriting task."""
    return ('# Inherited research experience\n'
            'Meta wrote these notes after completing earlier tasks in this task chain ('
            + ', '.join(experience['from_tasks']) + '). They come from different tasks and data: check them '
            'against this task\'s instructions, data and evidence. Host rules and this task\'s contract take '
            'precedence.\n\n' + experience['text'].strip())


def distillation_timing(chain, mode, seconds):
    """Host instruction for M-chain; `chain` is the Agent-visible chain context."""
    limit = ('This M-chain session has no hard wall-clock limit configured.' if seconds is None else
             f'This M-chain work phase has a hard wall-clock limit of {seconds} seconds ({seconds / 60:g} minutes), '
             'including history reads, model calls, edits and normal submission checks. '
             'Only bounded host validation and sealing may follow the deadline; model/tool work does not resume.')
    return DISTILLATION_TIMING + '\n' + limit + '\n' + encoded({
        'chain': {k: chain[k] for k in ('name', 'position', 'length')},
        'meta_self_evolution': mode == 'coevolve', 'experience_char_limit': EXPERIENCE_CHARS,
        'agent_bundle_byte_limit': BUNDLE_BYTES, 'session_seconds': seconds})


