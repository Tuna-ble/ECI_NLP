"""Stream subprocess output to notebook and disk, with periodic liveness messages."""
import codecs
from datetime import datetime
import os
from pathlib import Path
import selectors
import signal
import subprocess
import sys
import time


def run_logged(command, log_path, label, cwd=None, heartbeat_seconds=30, env_overrides=None, timeout_seconds=None):
    """Run a command, preserving partial lines and tqdm carriage returns."""
    if heartbeat_seconds <= 0:
        raise ValueError("heartbeat_seconds must be positive")
    if timeout_seconds is not None and timeout_seconds <= 0:
        raise ValueError('timeout_seconds must be positive')
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    env = dict(os.environ, PYTHONUNBUFFERED="1", PIP_PROGRESS_BAR="off")
    env.update(env_overrides or {})
    with log_path.open("a", encoding="utf-8") as log:
        def emit(message):
            sys.stdout.write(message)
            sys.stdout.flush()
            log.write(message)
            log.flush()

        def status(message):
            emit("\n[{}] {}: {}\n".format(datetime.now().strftime("%H:%M:%S"), label, message))

        status("START — log: {}".format(log_path))
        process = subprocess.Popen(command, cwd=cwd, env=env, stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT, start_new_session=True)
        decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        try:
            with selectors.DefaultSelector() as selector:
                selector.register(process.stdout, selectors.EVENT_READ)
                next_heartbeat = started + heartbeat_seconds
                while selector.get_map():
                    remaining = None if timeout_seconds is None else started + timeout_seconds - time.monotonic()
                    if remaining is not None and remaining <= 0:
                        raise TimeoutError(label + ': fold exceeded the time limit; stop and report to TV4')
                    wait = max(0, next_heartbeat - time.monotonic())
                    events = selector.select(timeout=wait if remaining is None else min(wait, remaining))
                    for key, _ in events:
                        chunk = os.read(key.fileobj.fileno(), 8192)
                        if chunk:
                            emit(decoder.decode(chunk))
                        else:
                            selector.unregister(key.fileobj)
                    if time.monotonic() >= next_heartbeat:
                        if process.poll() is None:
                            status("process running; elapsed {:.0f}s (not a progress estimate)".format(time.monotonic() - started))
                        next_heartbeat = time.monotonic() + heartbeat_seconds
            emit(decoder.decode(b"", final=True))
            # A process can close stdout before exiting; retain heartbeat and interrupt handling.
            while process.poll() is None:
                try:
                    remaining = None if timeout_seconds is None else started + timeout_seconds - time.monotonic()
                    if remaining is not None and remaining <= 0:
                        raise TimeoutError(label + ': fold exceeded the time limit; stop and report to TV4')
                    process.wait(timeout=heartbeat_seconds if remaining is None else min(heartbeat_seconds, remaining))
                except subprocess.TimeoutExpired:
                    status("process running; elapsed {:.0f}s (not a progress estimate)".format(time.monotonic() - started))
        except BaseException:
            try:
                os.killpg(process.pid, signal.SIGTERM)
                process.wait(timeout=5)
            except ProcessLookupError:
                pass
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
            status("INTERRUPTED — child process group stopped")
            raise
        finally:
            process.stdout.close()
        status("END — exit code {}, elapsed {:.1f}s".format(process.returncode, time.monotonic() - started))
        if process.returncode:
            raise subprocess.CalledProcessError(process.returncode, command)
