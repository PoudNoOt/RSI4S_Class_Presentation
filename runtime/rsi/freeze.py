"""Content-addressed infrastructure freeze, checked before live experiments."""
from __future__ import annotations

import hashlib
from pathlib import Path
from rsi.common import ROOT, digest, write_json

def sha(path):
    hasher = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            hasher.update(chunk)
    return hasher.hexdigest()


def code_hashes():
    paths = list(ROOT.glob('*.py')) + [ROOT/'requirements.txt']
    for folder in ('rsi','agent','benchmarks'):
        paths.extend(f for f in (ROOT/folder).rglob('*') if f.is_file() and '__pycache__' not in f.parts)
    return {str(f.relative_to(ROOT)):sha(f) for f in sorted(paths)}
