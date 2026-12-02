"""
sandbox_runner.py —— LLM 代码执行的进程内审计层

由 main.execute_python_code 以 `python -I -B sandbox_runner.py script.py` 启动。
它不是 OS 沙箱，但用 sys.addaudithook 再加四道限制：
  1) 禁止 socket 连接/DNS（防外联）；
  2) 禁止 subprocess / os.system / os.exec*（防提权/再起进程）；
  3) 只允许在本次临时工作目录内写文件（防改项目文件）；
  4) 禁止读取项目里的 .env / ingest.db / docs / chroma_data / uploads / logs 等敏感路径。

audit hook 一旦安装无法移除；脚本即使 catch 异常也无法解除这些限制。
高安全场景仍应使用无网络容器；本文件是“本机模式”的额外护栏。
"""
import os
import sys

WORK_ROOT = os.path.realpath(os.getcwd())
RUNNER_PATH = os.path.realpath(__file__)
PROJECT_ROOT = os.path.dirname(RUNNER_PATH)

_SENSITIVE_PATHS = {
    os.path.join(PROJECT_ROOT, ".env"),
    os.path.join(PROJECT_ROOT, "ingest.db"),
}
_SENSITIVE_DIRS = {
    os.path.join(PROJECT_ROOT, name)
    for name in ("docs", "chroma_data", "uploads", "logs", ".git", ".dsh-worktable")
}
_BLOCKED_EVENTS = {
    "socket.connect",
    "socket.getaddrinfo",
    "socket.gethostbyname",
    "socket.bind",
    "subprocess.Popen",
    "os.system",
    "os.exec",
    "os.spawn",
    "os.posix_spawn",
    "os.fork",
    "os.forkpty",
    "os.kill",
    "os.killpg",
    "os.setuid",
    "os.setgid",
    "os.chroot",
}


def _real(path) -> str:
    try:
        return os.path.realpath(os.fsdecode(path))
    except (TypeError, ValueError, OSError):
        return ""


def _under(path: str, root: str) -> bool:
    return path == root or path.startswith(root + os.sep)


def _sensitive(path: str) -> bool:
    if path in _SENSITIVE_PATHS:
        return True
    if os.path.basename(path) in {".env", "ingest.db"}:
        return True
    return any(_under(path, directory) for directory in _SENSITIVE_DIRS)


def _check_path(path, action: str) -> None:
    real = _real(path)
    if not real:
        return
    if action == "read" and _sensitive(real):
        raise PermissionError(f"沙箱拒绝读取敏感路径: {real}")
    if action in ("write", "remove") and not _under(real, WORK_ROOT):
        raise PermissionError(f"沙箱拒绝在临时目录外{action}: {real}")


def _hook(event, args):
    if event in _BLOCKED_EVENTS:
        raise PermissionError(f"沙箱拒绝操作: {event}")
    if event == "open":
        path = args[0] if args else None
        mode = args[1] if len(args) > 1 else ""
        flags = args[2] if len(args) > 2 else 0
        if not isinstance(path, (str, bytes, os.PathLike)):
            return
        write = isinstance(mode, str) and any(c in mode for c in "wax+")
        if isinstance(flags, int):
            write = write or bool(flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_APPEND))
        _check_path(path, "write" if write else "read")
    elif event in ("os.remove", "os.unlink", "os.rename", "os.replace", "os.rmdir"):
        for path in args[:2]:
            if isinstance(path, (str, bytes, os.PathLike)):
                _check_path(path, "remove")
    elif event in ("os.link", "os.symlink"):
        # 源路径不允许指向项目敏感文件；目标路径不允许写到临时目录外
        if args and isinstance(args[0], (str, bytes, os.PathLike)):
            _check_path(args[0], "read")
        if len(args) > 1 and isinstance(args[1], (str, bytes, os.PathLike)):
            _check_path(args[1], "write")
    elif event in ("os.mkdir", "os.makedirs"):
        for path in args[:1]:
            if isinstance(path, (str, bytes, os.PathLike)):
                _check_path(path, "write")


def main() -> int:
    if len(sys.argv) < 2:
        print("sandbox_runner: missing script path", file=sys.stderr)
        return 2
    script = os.path.realpath(sys.argv[1])
    if not _under(script, WORK_ROOT):
        print("sandbox_runner: script must be inside work root", file=sys.stderr)
        return 2

    sys.addaudithook(_hook)
    with open(script, "rb") as f:
        source = f.read()
    sys.argv = [script]
    namespace = {"__name__": "__main__", "__file__": script}
    exec(compile(source, script, "exec"), namespace, namespace)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
