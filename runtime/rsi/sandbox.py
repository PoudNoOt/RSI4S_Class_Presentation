"""Bubblewrap execution for agent steps, tools, fitting and frozen prediction.

The host supplies a minimal filesystem and an explicit environment. Bubblewrap
creates a new PID namespace for each command and loads a seccomp filter before
executing the interpreter.
"""
from __future__ import annotations

import ctypes
import errno
from functools import lru_cache
import json
import os
import re
import shutil
import signal
import stat
import subprocess
import sys
import time
from pathlib import Path


@lru_cache(maxsize=32)
def _gpu_uuid(process_id, gpu):
    """Resolve an assigned GPU once per host process, before confinement.

    UUIDs, rather than mutable device ordinals, are passed to CUDA. Including
    the PID prevents a forked worker from inheriting its parent's cached mapping.
    Only successful, single-device responses are cached; transient probe errors
    get bounded retries and persistent errors still fail closed.
    """
    command = ['nvidia-smi', '-i', gpu, '--query-gpu=uuid', '--format=csv,noheader']
    for attempt in range(3):
        try:
            probe = subprocess.run(command, capture_output=True, text=True,
                                   timeout=20, check=True)
        except (subprocess.TimeoutExpired, subprocess.CalledProcessError):
            if attempt == 2:
                raise
            time.sleep(1)
            continue
        value = probe.stdout.strip()
        if not re.fullmatch(r'GPU-[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}', value):
            raise RuntimeError('Cannot resolve assigned GPU UUID')
        return value


def bubblewrap_path():
    path = shutil.which("bwrap", path="/usr/bin:/bin")
    if not path:
        raise RuntimeError("Bubblewrap is required. Install the bubblewrap package (bwrap).")
    return path


def _seccomp_filter(restrict_affinity=False):
    """Export the existing syscall restrictions for bwrap --seccomp."""
    lib = ctypes.CDLL('libseccomp.so.2')
    lib.seccomp_init.argtypes = [ctypes.c_uint32]
    lib.seccomp_init.restype = ctypes.c_void_p
    lib.seccomp_syscall_resolve_name.argtypes = [ctypes.c_char_p]
    lib.seccomp_rule_add.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int, ctypes.c_uint]
    lib.seccomp_export_bpf.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.seccomp_release.argtypes = [ctypes.c_void_p]
    ctx = lib.seccomp_init(0x7fff0000)  # SCMP_ACT_ALLOW
    if not ctx:
        raise RuntimeError('seccomp_init failed')
    denied = ('connect', 'sendto', 'sendmsg', 'sendmmsg',
              'ptrace', 'process_vm_readv', 'process_vm_writev', 'pidfd_getfd',
              'mount', 'umount2', 'pivot_root', 'chroot', 'unshare', 'setns',
              'bpf', 'perf_event_open', 'open_by_handle_at', 'name_to_handle_at',
              'io_uring_setup', 'keyctl', 'add_key', 'request_key', 'reboot')
    if restrict_affinity:
        denied += ('sched_setaffinity',)
    try:
        class Compare(ctypes.Structure):
            _fields_ = [('arg', ctypes.c_uint), ('op', ctypes.c_int),
                        ('datum_a', ctypes.c_uint64), ('datum_b', ctypes.c_uint64)]
        lib.seccomp_rule_add_array.argtypes = [ctypes.c_void_p, ctypes.c_uint32,
                                               ctypes.c_int, ctypes.c_uint, ctypes.POINTER(Compare)]
        # CUDA 590 initializes a local Unix listener for UVM file descriptors.
        # Internet sockets and outgoing connections/messages remain forbidden.
        comparison = Compare(0, 1, 1, 0)  # arg0 != AF_UNIX, SCMP_CMP_NE=1
        if lib.seccomp_rule_add_array(ctx, 0x50000 | errno.EPERM,
                                     lib.seccomp_syscall_resolve_name(b'socket'),
                                     1, ctypes.byref(comparison)) != 0:
            raise RuntimeError('seccomp socket rule failed')
        for name in denied:
            num = lib.seccomp_syscall_resolve_name(name.encode())
            if num >= 0 and lib.seccomp_rule_add(ctx, 0x50000 | errno.EPERM, num, 0) != 0:
                raise RuntimeError(f'seccomp rule failed: {name}')
        fd = os.memfd_create('mat05-seccomp', os.MFD_CLOEXEC)
        try:
            if lib.seccomp_export_bpf(ctx, fd) != 0:
                raise RuntimeError('seccomp_export_bpf failed')
            os.lseek(fd, 0, os.SEEK_SET)
            return fd
        except BaseException:
            os.close(fd)
            raise
    finally:
        lib.seccomp_release(ctx)


def assert_plain_tree(root, ignore=()):
    """Reject user-controlled links/devices before any privileged snapshot/read."""
    root = Path(root)
    if not stat.S_ISDIR(root.lstat().st_mode):
        raise ValueError('Workspace root must be a real directory')
    for base, dirs, files in os.walk(root, followlinks=False):
        dirs[:] = [name for name in dirs if name not in ignore]
        for name in dirs + files:
            if name in ignore:
                continue
            path = Path(base) / name
            mode = path.lstat().st_mode
            if not (stat.S_ISREG(mode) or stat.S_ISDIR(mode)):
                raise ValueError(f'Workspace contains a link or special file: {path.relative_to(root)}')
            if stat.S_ISREG(mode) and path.stat().st_nlink != 1:
                raise ValueError(f'Workspace contains a hard link: {path.relative_to(root)}')


def prepare_workspace(root):
    """Restore writable copies of sealed artifacts without following links."""
    root = Path(root)
    if not stat.S_ISDIR(root.lstat().st_mode):
        raise ValueError('Workspace root must be a real directory')
    for base, dirs, files in os.walk(root, followlinks=False):
        os.chmod(base, 0o700, follow_symlinks=False)
        dirs[:] = [name for name in dirs if stat.S_ISDIR((Path(base) / name).lstat().st_mode)]
        for name in files:
            path = Path(base) / name
            info = path.lstat()
            if stat.S_ISREG(info.st_mode) and info.st_nlink == 1:
                os.chmod(path, (info.st_mode & 0o111) | 0o600, follow_symlinks=False)


def prepare_frozen_workspace(root):
    """Only output and scratch are writable bind mounts in a frozen workspace."""
    root = Path(root)
    assert_plain_tree(root)
    # A copied artifact may already be sealed. Create the mount points before
    # sealing the parent so an unprivileged launcher can prepare them.
    root.chmod(0o700)
    try:
        for name in ('output', '.tmp'):
            (root / name).mkdir(exist_ok=True)
    finally:
        root.chmod(0o555)
    for path in root.rglob('*'):
        path.chmod(0o555 if path.is_dir() or path.stat().st_mode & 0o111 else 0o444)
    for name in ('output', '.tmp'):
        prepare_workspace(root / name)


def process_resources(pid):
    """Sample only this invocation, including children that started new sessions."""
    import psutil
    try:
        root = psutil.Process(pid)
        processes = [root, *root.children(recursive=True)]
    except psutil.Error:
        return 0
    rss = 0
    for process in processes:
        try:
            rss += process.memory_info().rss
        except psutil.Error:
            continue
    return rss


def validate_resources(value):
    value = dict(value or {})
    if set(value) - {'cpu_affinity', 'threads', 'memory_limit_bytes', 'max_processes'}:
        raise ValueError('Unknown sandbox resource setting')
    cpus = value.get('cpu_affinity')
    if cpus is not None and (not isinstance(cpus, list) or not cpus or
            any(type(cpu) is not int or cpu not in os.sched_getaffinity(0) for cpu in cpus) or
            len(cpus) != len(set(cpus))):
        raise ValueError('cpu_affinity must be a nonempty unique subset of allowed CPUs')
    for key in ('threads', 'memory_limit_bytes', 'max_processes'):
        if key in value and (type(value[key]) is not int or value[key] < 1):
            raise ValueError('Invalid sandbox resource setting: ' + key)
    return value


class Sandbox:
    def __init__(self, python, problem, workspace, logs, gpu, read_extra=(), env_extra=None,
                 limits=None, frozen_workspace=False, audit_sources=False, write_extra=()):
        if sys.platform != 'linux':
            raise RuntimeError('Bubblewrap requires Linux with user namespace support')
        self.bwrap = bubblewrap_path()
        # Keep the virtualenv entry path: resolving a venv's python symlink
        # silently switches to its base environment and loses task dependencies.
        self.python = str(Path(python).absolute())
        self.problem, self.workspace, self.logs = map(lambda p: Path(p).resolve(), (problem, workspace, logs))
        if gpu is not None and (type(gpu) is not int or gpu < 0):
            raise ValueError('GPU must be a nonnegative device index')
        self.gpu = gpu
        self.frozen_workspace, self.audit_sources = frozen_workspace, audit_sources
        self.limits = validate_resources(limits)
        self.gpu_uuid = ''
        if gpu is not None:
            self.gpu_uuid = _gpu_uuid(os.getpid(), str(gpu))
        self.read_extra = [str(Path(path).resolve()) for path in read_extra]
        self.env_extra = env_extra or {}
        # These paths come only from the host, never from an Agent request.
        self.write_extra = [str(Path(path).resolve()) for path in write_extra]
        if frozen_workspace and self.write_extra:
            raise ValueError('Frozen inference cannot grant additional writable directories')
        protected = [self.problem, self.logs, *map(Path, self.read_extra)]
        for writable in [self.workspace, *map(Path, self.write_extra)]:
            if any(writable.is_relative_to(path) or path.is_relative_to(writable) for path in protected):
                raise ValueError('Writable directory overlaps protected files: ' + str(writable))
        self.workspace.mkdir(parents=True, exist_ok=True)
        self.logs.mkdir(parents=True, exist_ok=True)
        self.index = 0

    def run(self, code, timeout):
        if timeout is not None and timeout <= 0:
            raise TimeoutError('No solve budget left')
        if not isinstance(code, str) or len(code.encode()) > 100000:
            raise ValueError('Python action too large')
        # The caller supplies its remaining budget. Preparing a large inherited
        # workspace must not grant the scientific process extra time.
        started = time.monotonic()
        deadline = float('inf') if timeout is None else started + timeout
        from rsi.host_io import run_io
        run_io('prepare_frozen_workspace' if self.frozen_workspace else 'prepare_workspace',
               deadline, workspace=str(self.workspace))
        for path in self.write_extra:
            run_io('prepare_workspace', deadline, workspace=path)
        self.index += 1

        def observe_sources(phase):
            try:
                return run_io('source_snapshot', deadline, workspace=str(self.workspace),
                              directory=str(self.logs/'source-audit'), name=f'exec-{self.index:03d}-{phase}')
            except Exception as exc:
                # Missing observation must be explicit; it must not prevent
                # commands that repair a malformed scientific workspace.
                return dict(complete=False, error=f'{type(exc).__name__}: {exc}')
        source_before = observe_sources('before') if self.audit_sources else None
        config = self.logs / f'exec-{self.index:03d}.json'
        log = self.logs / f'exec-{self.index:03d}.log'
        config.write_text(json.dumps(dict(python=self.python, problem=str(self.problem),
                                         workspace=str(self.workspace), gpu=self.gpu,
                                         gpu_uuid=self.gpu_uuid,
                                         bwrap=self.bwrap, code=code, read_extra=self.read_extra,
                                         write_extra=self.write_extra,
                                         env_extra=self.env_extra, limits=self.limits,
                                         frozen_workspace=self.frozen_workspace)))
        config.chmod(0o600)
        reason = None
        peak_rss, resource_samples, next_resource_check = 0, 0, 0
        env = {'PATH': '/usr/bin:/bin', 'LANG': 'C.UTF-8'}
        with log.open('wb') as output:
            if time.monotonic() >= deadline:
                raise TimeoutError('Sandbox preparation exhausted action deadline')
            proc = subprocess.Popen([self.python, '-I', str(Path(__file__).resolve()), str(config)],
                                    env=env, stdout=output, stderr=subprocess.STDOUT,
                                    stdin=subprocess.DEVNULL, start_new_session=True, close_fds=True)
            try:
                while proc.poll() is None:
                    if time.monotonic() >= next_resource_check:
                        rss = process_resources(proc.pid)
                        if rss:
                            peak_rss = max(peak_rss, rss)
                            resource_samples += 1
                        next_resource_check = time.monotonic() + .5
                        if (self.limits.get('memory_limit_bytes')
                                and rss > self.limits['memory_limit_bytes']):
                            reason = 'memory_limit'
                            break
                    if time.monotonic() >= deadline:
                        reason = 'timeout'
                        break
                    if log.stat().st_size > 16 * 1024 * 1024:
                        reason = 'output_limit'
                        break
                    time.sleep(0.1)
            finally:
                # The bwrap monitor owns the namespace. --die-with-parent and
                # PID 1 exit also terminate children in other process groups.
                if proc.poll() is None:
                    try:
                        os.killpg(proc.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    proc.wait()
        with log.open('rb') as stream:
            stream.seek(max(0, log.stat().st_size - 16000))
            tail = stream.read().decode(errors='replace')
        result = {'returncode': proc.returncode, 'reason': reason,
                'time_limit_seconds': timeout,
                'seconds': time.monotonic() - started, 'stdout': tail, 'log': str(log),
                'peak_sampled_rss_bytes': peak_rss if resource_samples else None,
                'resource_samples': resource_samples, 'rss_sample_interval_seconds': .5,
                'confinement': 'Bubblewrap + seccomp',
                'resource_limits': self.limits}
        if self.audit_sources:
            from rsi.common import write_json
            import hashlib
            report = dict(code=code, before=source_before, after=observe_sources('after'),
                          process={key: result[key] for key in ('returncode', 'reason', 'seconds', 'log')},
                          scope='Host-recorded command and source observations; actual fitting membership is not proven')
            audit = self.logs/f'exec-{self.index:03d}.audit.json'
            write_json(audit, report); audit.chmod(0o444)
            result['execution_audit'] = dict(path=str(audit), sha256=hashlib.sha256(audit.read_bytes()).hexdigest(),
                complete=bool(report['before'].get('complete') and report['after'].get('complete')))
        return result


def _environment(config):
    limits = config['limits']
    workspace = Path(config['workspace'])
    tmp = workspace / '.tmp' if config['frozen_workspace'] else Path('/tmp')
    # Only these inherited variables reach scientific code; never API credentials.
    env = {'PATH': str(Path(config['python']).parent) + ':/usr/bin:/bin',
           'HOME': str(tmp), 'TMPDIR': str(tmp), 'XDG_CACHE_HOME': str(tmp),
           'PYTHONNOUSERSITE': '1', 'PYTHONDONTWRITEBYTECODE': '1', 'PYTHONUNBUFFERED': '1', 'LANG': 'C.UTF-8',
           'OPENBLAS_NUM_THREADS': str(limits.get('threads', 4)),
           'OMP_NUM_THREADS': str(limits.get('threads', 4)),
           'MKL_NUM_THREADS': str(limits.get('threads', 4)),
           'CUDA_VISIBLE_DEVICES': config['gpu_uuid'], 'CUDA_DEVICE_ORDER': 'PCI_BUS_ID',
           'DATA_DIR': str(Path(config['problem']) / 'data'),
           'PROBLEM_DIR': config['problem'], 'OUTPUT_DIR': str(workspace / 'output'),
           'WORKSPACE': str(workspace)}
    env.update(config.get('env_extra', {}))
    return env


def _mounts(config):
    """Mount only the interpreter, explicit inputs and command-owned outputs."""
    python = Path(config['python'])
    prefix = python.parents[1]
    problem = Path(config['problem'])
    workspace = Path(config['workspace'])
    inputs = [problem, *map(Path, config['read_extra'])]
    writable = [workspace, *map(Path, config['write_extra'])]
    if config['frozen_workspace']:
        inputs.append(workspace)
        writable = [workspace / 'output', workspace / '.tmp']
    system = [Path(p) for p in ('/usr', '/bin', '/lib', '/lib64', '/etc/ld.so.cache',
                               '/etc/alternatives', '/sys/devices/system/cpu', '/sys/devices/system/node')]
    if config['gpu'] is not None:
        system = [p for p in system if not p.is_relative_to('/sys/devices')]
        system.extend(map(Path, ('/sys/bus/pci', '/sys/devices')))
    for path in (prefix, Path(sys.base_prefix)):
        if (path == Path('/') or Path.home().is_relative_to(path)
                or any(p.is_relative_to(path) for p in (problem, workspace))):
            raise ValueError('Use a dedicated Python environment outside the experiment directories')
        if not any(path.is_relative_to(p) for p in system):
            system.append(path)

    args = []
    for path in dict.fromkeys(system):
        if path.exists():
            args.extend(['--ro-bind', str(path), str(path)])
    if config['gpu'] is not None:
        device = Path(f'/dev/nvidia{config["gpu"]}')
        for path in (Path('/dev/nvidiactl'), Path('/dev/nvidia-uvm'), device):
            args.extend(['--dev-bind', str(path), str(path)])
        if Path('/dev/nvidia-uvm-tools').exists():
            args.extend(['--dev-bind', '/dev/nvidia-uvm-tools', '/dev/nvidia-uvm-tools'])
    for path in dict.fromkeys(inputs):
        if not path.is_absolute() or path == Path('/') or path == Path.home():
            raise ValueError('Invalid read-only mount: ' + str(path))
        args.extend(['--ro-bind', str(path), str(path)])
    for path in writable:
        if not path.is_absolute() or path == Path('/') or path == Path.home():
            raise ValueError('Invalid writable mount: ' + str(path))
        if any(path.is_relative_to(p) or p.is_relative_to(path) for p in inputs
               if not (config['frozen_workspace'] and p == workspace)):
            raise ValueError('Writable mount overlaps a read-only input: ' + str(path))
        args.extend(['--bind', str(path), str(path)])
    return args


def _command(config, filter_fd):
    # The payload is PID 1, so its exit destroys the namespace even if a
    # subprocess daemonized or started a separate session.
    args = [config['bwrap'], '--unshare-user', '--disable-userns', '--unshare-pid',
            '--unshare-net', '--unshare-ipc', '--unshare-uts', '--cap-drop', 'ALL',
            '--die-with-parent', '--new-session', '--as-pid-1', '--clearenv',
            '--proc', '/proc', '--dev', '/dev', '--tmpfs', '/tmp']
    if os.geteuid() == 0:
        args.extend(['--uid', '65534', '--gid', '65534'])
    args.extend(_mounts(config))
    for key, value in _environment(config).items():
        args.extend(['--setenv', key, value])
    args.extend(['--remount-ro', '/', '--chdir', config['workspace'], '--seccomp', str(filter_fd),
                 '--', config['python'], '-c', config['code']])
    return args


def _child(config_path):
    import resource

    config = json.loads(Path(config_path).read_text())
    limits = config['limits']
    if limits.get('cpu_affinity'):
        os.sched_setaffinity(0, limits['cpu_affinity'])
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    resource.setrlimit(resource.RLIMIT_NOFILE, (2048, 2048))
    max_processes = limits.get('max_processes', 512)
    resource.setrlimit(resource.RLIMIT_NPROC, (max_processes, max_processes))
    resource.setrlimit(resource.RLIMIT_FSIZE, (16 * 1024**3, 16 * 1024**3))
    os.umask(0o077)
    # No agent code runs before bwrap has finished installing the namespaces,
    # mounts and filter. The API credential descriptor is never inherited.
    fd = _seccomp_filter(restrict_affinity=bool(limits.get('cpu_affinity')))
    try:
        command = _command(config, fd)
        os.set_inheritable(fd, True)
        os.execve(command[0], command, {'PATH': '/usr/bin:/bin', 'LANG': 'C.UTF-8'})
    finally:
        os.close(fd)


if __name__ == '__main__':
    _child(sys.argv[1])
