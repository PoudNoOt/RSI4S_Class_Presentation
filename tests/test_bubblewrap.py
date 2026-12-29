"""Mount policy tests and Linux integration tests for the MAT_05 sandbox."""
import os
from pathlib import Path, PurePosixPath
import shutil
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "runtime"))

from rsi import sandbox


class CommandTests(unittest.TestCase):
    def setUp(self):
        self.config = {
            "python": "/opt/venv/bin/python", "bwrap": "/usr/bin/bwrap",
            "workspace": "/work/job/scratch", "problem": "/work/job/public",
            "read_extra": ["/work/job/history"], "write_extra": ["/work/job/source"],
            "frozen_workspace": False, "gpu": None, "gpu_uuid": "", "limits": {"threads": 1},
            "env_extra": {"HISTORY_DIR": "/work/job/history"}, "code": "print(1)",
        }

    def command(self):
        class LinuxPath(PurePosixPath):
            def exists(self):
                return True

            @classmethod
            def home(cls):
                return cls("/home/test")

        with patch.object(sandbox.os, "geteuid", return_value=1000, create=True), \
                patch.object(sandbox.sys, "base_prefix", "/usr"), \
                patch.object(sandbox, "Path", LinuxPath):
            return sandbox._command(self.config, 17)

    @staticmethod
    def mounts(command, option):
        return [(command[i+1], command[i+2]) for i, value in enumerate(command) if value == option]

    def test_namespace_and_environment(self):
        command = self.command()
        for flag in ("--unshare-user", "--disable-userns", "--unshare-net", "--unshare-ipc",
                     "--unshare-pid", "--unshare-uts", "--as-pid-1", "--new-session",
                     "--die-with-parent", "--clearenv"):
            self.assertIn(flag, command)
        self.assertEqual(command[command.index("--seccomp") + 1], "17")
        self.assertEqual(command[command.index("--cap-drop") + 1], "ALL")
        self.assertEqual(command[-4:], ["--", "/opt/venv/bin/python", "-c", "print(1)"])
        self.assertNotIn("DEEPSEEK_API_KEY", command)
        self.assertNotIn("--dev-bind", command)
        self.assertEqual(self.mounts(command, "--bind"), [
            ("/work/job/scratch", "/work/job/scratch"), ("/work/job/source", "/work/job/source")])
        readonly = self.mounts(command, "--ro-bind")
        for path in ("/opt/venv", "/work/job/public", "/work/job/history"):
            self.assertIn((path, path), readonly)
        self.assertNotIn(("/", "/"), readonly)
        self.assertNotIn(("/work/job", "/work/job"), readonly)

    def test_frozen_prediction(self):
        self.config.update(frozen_workspace=True, write_extra=[])
        command = self.command()
        workspace = self.config["workspace"]
        self.assertIn((workspace, workspace), self.mounts(command, "--ro-bind"))
        self.assertEqual(self.mounts(command, "--bind"),
                         [(workspace + suffix, workspace + suffix) for suffix in ("/output", "/.tmp")])
        self.assertLess(command.index(workspace), command.index("--bind"))

    def test_only_assigned_gpu_is_mounted(self):
        self.config.update(gpu=2, gpu_uuid="GPU-123")
        command = self.command()
        devices = {path for path, _ in self.mounts(command, "--dev-bind")}
        self.assertEqual(devices, {"/dev/nvidia2", "/dev/nvidiactl", "/dev/nvidia-uvm", "/dev/nvidia-uvm-tools"})
        self.assertIn("GPU-123", command)

    def test_reject_unsafe_mounts(self):
        self.config["write_extra"] = ["/work/job/public/data"]
        with self.assertRaises(ValueError):
            self.command()
        self.config.update(write_extra=[], python="/work/job/bin/python")
        with self.assertRaises(ValueError):
            self.command()

    def test_missing_bwrap_is_fatal(self):
        with patch.object(shutil, "which", return_value=None):
            with self.assertRaisesRegex(RuntimeError, "Bubblewrap"):
                sandbox.bubblewrap_path()


@unittest.skipUnless(sys.platform == "linux", "Bubblewrap needs a Linux kernel")
class BubblewrapTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.inputs = self.root / "input"
        self.inputs.mkdir()
        self.workspace = self.root / "workspace"
        self.logs = self.root / "logs"

    def launcher(self, **kwargs):
        return sandbox.Sandbox(sys.executable, self.inputs, self.workspace, self.logs, None, **kwargs)

    def test_preflight(self):
        from benchmarks.naturebench_active.preflight import check_bubblewrap
        with patch.dict(os.environ, {"DEEPSEEK_API_KEY": "test-only"}):
            report = check_bubblewrap(self.root, None, [min(os.sched_getaffinity(0))])
        self.assertEqual(report["backend"], "Bubblewrap + seccomp")

    def test_writable_source_and_readonly_history(self):
        source = self.root / "source"
        history = self.root / "history"
        source.mkdir()
        history.mkdir()
        (history / "note").write_text("evidence")
        runner = self.launcher(read_extra=[history], write_extra=[source],
                               env_extra={"HISTORY_DIR": str(history), "SOURCE": str(source)})
        result = runner.run("""
import os
from pathlib import Path
note = Path(os.environ['HISTORY_DIR']) / 'note'
assert note.read_text() == 'evidence'
try:
    note.unlink()
except OSError:
    pass
else:
    raise AssertionError('history was writable')
Path(os.environ['SOURCE'], 'change').write_text('new')
""", 15)
        self.assertEqual(result["returncode"], 0, result["stdout"])
        self.assertEqual((source / "change").read_text(), "new")
        self.assertEqual((history / "note").read_text(), "evidence")

    def test_frozen_prediction_and_hidden_training_data(self):
        runner = self.launcher(frozen_workspace=True)
        (self.workspace / "model.py").write_text("original")
        (self.root / "training").write_text("private")
        result = runner.run("""
from pathlib import Path
assert not Path('../training').exists()
for path in ('model.py', 'new_file'):
    try:
        Path(path).write_text('forbidden')
    except OSError:
        pass
    else:
        raise AssertionError(path)
Path('output/result').write_text('prediction')
Path('.tmp/scratch').touch()
""", 15)
        self.assertEqual(result["returncode"], 0, result["stdout"])
        self.assertEqual((self.workspace / "model.py").read_text(), "original")
        self.assertEqual((self.workspace / "output/result").read_text(), "prediction")

    def test_timeout_and_background_cleanup(self):
        runner = self.launcher()
        result = runner.run("import time; time.sleep(40)", 2)
        self.assertEqual(result["reason"], "timeout", result["stdout"])
        result = runner.run("""
import subprocess, sys
from pathlib import Path
child = subprocess.Popen([sys.executable, '-c',
                          "import time; time.sleep(1); open('escaped', 'w').close()"], start_new_session=True)
assert child.poll() is None
Path('started').touch()
""", 10)
        self.assertEqual(result["returncode"], 0, result["stdout"])
        self.assertTrue((self.workspace / "started").exists())
        time.sleep(1.1)
        self.assertFalse((self.workspace / "escaped").exists())


if __name__ == "__main__":
    unittest.main()
