"""Host-only SQLite storage. Agents see records through the capability bridge."""
from __future__ import annotations

from contextlib import closing, contextmanager
import json
from pathlib import Path
import sqlite3

from rsi.common import encoded, write_json
from rsi.memory_policy import experience_key, summarize_experience


@contextmanager
def transaction(path, *, write=False):
    with closing(sqlite3.connect(path, timeout=10)) as db, db:
        db.execute("BEGIN IMMEDIATE" if write else "BEGIN")
        yield db


class RunMemoryBank:
    """One live record per Task stage. Expired handoffs remain in the audit archive."""

    def __init__(self, directory):
        self.path = Path(directory) / "run_memory.sqlite"
        self.archive = Path(directory) / "memory_records"
        with transaction(self.path, write=True) as db:
            db.execute("""CREATE TABLE IF NOT EXISTS rounds (
                stage TEXT PRIMARY KEY, memory_id TEXT UNIQUE, group_key TEXT,
                retained INTEGER NOT NULL, record TEXT NOT NULL)""")

    def save(self, record):
        stage = record["stage"]
        key = experience_key(record, shared=False)
        with transaction(self.path, write=True) as db:
            if db.execute("SELECT 1 FROM rounds WHERE stage = ?", (stage,)).fetchone():
                raise ValueError("This round has already been recorded")
            db.execute("DELETE FROM rounds WHERE retained = 0")
            db.execute("INSERT INTO rounds VALUES (?,?,?,?,?)",
                       (stage, record["id"], key, bool(record["flags"]), encoded(record)))
            write_json(self.archive / (stage + ".json"), record)

    def read(self, memory_id):
        with transaction(self.path) as db:
            row = db.execute("SELECT record FROM rounds WHERE memory_id = ?", (memory_id,)).fetchone()
        if not row:
            raise ValueError("No readable memory in this experiment")
        return json.loads(row[0])

    def history(self, latest):
        """Return the most recent observation per earlier hypothesis and change."""
        with transaction(self.path) as db:
            rows = db.execute("SELECT group_key,record FROM rounds WHERE retained=1 ORDER BY stage DESC")
            seen = set()
            result = []
            for key, value in rows:
                record = json.loads(value)
                if record["id"] != latest and key not in seen:
                    result.append(record)
                    seen.add(key)
            return result

    def archived(self):
        for path in sorted(self.archive.glob("T*.json")):
            yield json.loads(path.read_text(encoding="utf-8"))


class SharedTaskMemoryBank:
    """One database per task. Every publication commits a new immutable version."""

    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        with transaction(self.path, write=True) as db:
            db.execute("""CREATE TABLE IF NOT EXISTS publications (
                version INTEGER PRIMARY KEY, experiment TEXT UNIQUE NOT NULL)""")
            db.execute("""CREATE TABLE IF NOT EXISTS experiences (
                key TEXT, version INTEGER, payload TEXT NOT NULL, PRIMARY KEY(key, version))""")
            db.execute("""CREATE TABLE IF NOT EXISTS scores (
                source TEXT PRIMARY KEY, scope TEXT, version INTEGER, score REAL NOT NULL)""")
            db.execute("""CREATE TABLE IF NOT EXISTS failure_reports (
                version INTEGER, stage TEXT, scope TEXT, payload TEXT NOT NULL,
                PRIMARY KEY(version, stage))""")
        self.path.chmod(0o600)

    @staticmethod
    def _latest(db, version):
        rows = db.execute("""SELECT key, payload FROM experiences WHERE (key, version) IN
                (SELECT key, max(version) FROM experiences WHERE version <= ? GROUP BY key)
                ORDER BY key""", (version,))
        return {key: json.loads(payload) for key, payload in rows}

    @staticmethod
    def _best(db, version, experiences):
        invalid = {row["id"] for item in experiences.values() if item["status"] == "invalid"
                   for row in item["examples"]}
        best = {}
        for source, scope, score in db.execute("SELECT source,scope,score FROM scores WHERE version <= ?", (version,)):
            if source not in invalid:
                best[scope] = min(score, best.get(scope, float("inf")))
        return best

    def snapshot(self, version=None):
        with transaction(self.path) as db:
            current = db.execute("SELECT coalesce(max(version),0) FROM publications").fetchone()[0]
            if version is None:
                version = current
            if type(version) is not int or not 0 <= version <= current:
                raise ValueError("Unknown Shared Task Memory Bank version")
            experiences = self._latest(db, version)
            return version, experiences, self._best(db, version, experiences)

    def recent_failures(self, version, scope):
        """Diagnostic hints are scoped to the frozen snapshot, outside score ranking."""
        with transaction(self.path) as db:
            rows = db.execute("""SELECT payload FROM failure_reports WHERE version <= ? AND scope = ?
                              ORDER BY version DESC, stage DESC LIMIT 3""", (version, scope))
            return [json.loads(row[0]) for row in rows]

    def publish(self, experiment, records, *, failures=(), failure_scope=None):
        """Recheck the best scores under a write lock, including concurrent publications."""
        with transaction(self.path, write=True) as db:
            prior = db.execute("SELECT version FROM publications WHERE experiment=?", (experiment,)).fetchone()
            if prior:
                return prior[0]
            version = db.execute("INSERT INTO publications(experiment) VALUES (?)", (experiment,)).lastrowid
            for report in failures:
                brief = {key: report[key] for key in ("stage", "status", "operation", "message")}
                db.execute("INSERT INTO failure_reports VALUES (?,?,?,?)",
                           (version, report["stage"], failure_scope, encoded(dict(brief, experiment=experiment))))
            if not records:
                return version
            latest = self._latest(db, version - 1)
            best = self._best(db, version - 1, latest)
            updated = {}
            for record in records:
                result = record["result"]
                scope, score = result["scope"], result["score"]
                if score is None or result["reused"]:
                    continue
                execution = record.get("task_execution") or {}
                if (execution.get("model_reused") and not execution["training_changed"]
                        and not execution["validation_changed"] and record["stage"] != "T00"):
                    continue
                db.execute("INSERT INTO scores VALUES (?,?,?,?)", (record["id"], scope, version, score))
                if score < best.get(scope, float("inf")):
                    best[scope] = score
                    updated[scope] = record["id"]
            changes = {}
            for record in records:
                selected = self._candidate(record, updated)
                if not selected:
                    continue
                key = experience_key(record, shared=True)
                old = latest.get(key, {})
                if old.get("status") in ("invalid", "review"):
                    continue
                examples = changes.setdefault(key, list(old.get("examples", [])))
                examples.append(selected)
            for key, examples in changes.items():
                value = summarize_experience(key, examples)
                db.execute("INSERT INTO experiences VALUES (?,?,?)", (key, version, encoded(value)))
            return version

    @staticmethod
    def _candidate(record, updated):
        result, note = record["result"], record["note"]
        if (not record["verified_evidence"] or result["reused"] or not record["start"].get("artifact")
                or not note.get("applicable_when") or not note.get("next_action")):
            return None
        reasons = set(result["flags"]) - {"baseline", "best"}
        if updated.get(result["scope"]) == record["id"]:
            reasons.add("best")
        if not reasons:
            return None
        return {**record, "flags": sorted(reasons)}

    def mark(self, memory_id, status, reason):
        """Version a correction without rewriting data seen by running experiments."""
        if status not in ("invalid", "review") or not reason.strip():
            raise ValueError("Specify invalid or review and a reason")
        with transaction(self.path, write=True) as db:
            version = db.execute("SELECT coalesce(max(version),0) FROM publications").fetchone()[0]
            key = memory_id.removeprefix("shared:")
            value = self._latest(db, version).get(key)
            if not value:
                raise ValueError("Unknown shared memory")
            value.update(status=status, status_reason=reason)
            revision = db.execute("INSERT INTO publications(experiment) VALUES (?)",
                                  ("review:" + str(version + 1),)).lastrowid
            db.execute("INSERT INTO experiences VALUES (?,?,?)", (key, revision, encoded(value)))
            return revision
