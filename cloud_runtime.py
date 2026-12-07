"""Cloud-only process isolation for the unchanged V4.1 RAG assistant.

The Streamlit process never loads neural models in cloud mode. A fresh Python
worker handles one question and exits before the next question can start.
Local CLI, notebooks, preparation and evaluation remain untouched.
"""
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
from threading import Lock
from contextlib import redirect_stdout

PROJECT_ROOT = Path(__file__).resolve().parent
_WORKER = PROJECT_ROOT / 'cloud_runtime.py'
_QUERY_LOCK = Lock()


def cloud_enabled():
    """Auto-detect Community Cloud's checkout; allow explicit local override."""
    mode = os.getenv('RAG_CLOUD_MODE', 'auto').strip().lower()
    if mode in ('1', 'true', 'yes', 'on'):
        return True
    if mode in ('0', 'false', 'no', 'off'):
        return False
    if mode != 'auto':
        raise ValueError('RAG_CLOUD_MODE must be auto, 1 or 0.')
    return PROJECT_ROOT.is_relative_to(Path('/mount/src'))


def _timeout():
    value = int(os.getenv('RAG_CLOUD_TIMEOUT', '600'))
    if not 1 <= value <= 3600:
        raise ValueError('RAG_CLOUD_TIMEOUT must be between 1 and 3600 seconds.')
    return value


def _terminate(proc):
    # A process group also contains Tesseract or other descendants of a worker.
    # Community Cloud and the supported local Mac environment are POSIX.
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    proc.wait()


def isolated_ask(question, approach='M4'):
    """Return the original ask() result, only after the worker has exited."""
    if approach not in ('M1', 'M2', 'M3', 'M4'):
        raise ValueError('Choose M1, M2, M3 or M4.')
    if not isinstance(question, str) or not question.strip():
        raise ValueError('Enter a question.')
    timeout = _timeout()
    # The imported module is shared across Streamlit sessions/reruns. Do not
    # allow two memory-heavy inference workers to run on the same app process.
    if not _QUERY_LOCK.acquire(blocking=False):
        raise RuntimeError('Another question is being processed. Please try again once it finishes.')
    try:
        with tempfile.TemporaryDirectory(prefix='chambal-rag-') as temp:
            result_path = Path(temp) / 'result.json'
            env = os.environ.copy()
            # Keep model precision, image size, retrieval and generation unchanged.
            # Limit CPU thread pools unless deployment already specifies limits.
            for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
                env.setdefault(name, '2')
            env.setdefault('TOKENIZERS_PARALLELISM', 'false')
            payload = json.dumps({'question': question, 'approach': approach}, ensure_ascii=False)
            print(f'[Cloud RAG] Starting isolated {approach} worker', flush=True)
            proc = subprocess.Popen(
                [sys.executable, str(_WORKER), '--worker', str(result_path)],
                cwd=str(PROJECT_ROOT), env=env, stdin=subprocess.PIPE,
                text=True, encoding='utf-8', start_new_session=True,
            )
            try:
                proc.communicate(input=payload, timeout=timeout)
            except subprocess.TimeoutExpired as exc:
                _terminate(proc)
                raise RuntimeError(f'Cloud inference exceeded {timeout} seconds. Try a simpler question or run locally.') from exc
            except BaseException:
                _terminate(proc)
                raise
            print(f'[Cloud RAG] Worker {proc.pid} exited (code {proc.returncode}); worker memory released', flush=True)
            if proc.returncode != 0:
                hint = (' The worker was killed; cloud memory limits may be responsible.'
                        if proc.returncode in (-9, 137) else '')
                raise RuntimeError(f'Cloud inference worker exited with code {proc.returncode}.{hint} Check the deployment logs or run locally.')
            if not result_path.is_file():
                raise RuntimeError('Cloud inference worker returned no result. Check the deployment logs.')
            message = json.loads(result_path.read_text(encoding='utf-8'))
            if not message.get('ok'):
                raise RuntimeError(f"{message.get('error_type', 'Inference error')}: {message.get('error', 'Unknown error')}")
            return message['result']
    finally:
        _QUERY_LOCK.release()


def _worker_main(result_path):
    # Import the original backend exclusively in this short-lived process.
    # Diagnostics and all evidence fields are returned unchanged as JSON.
    import traceback
    try:
        with redirect_stdout(sys.stderr):
            request = json.load(sys.stdin)
            from src.assistant import ask
            result = ask(request['question'], approach=request['approach'])
        message = {'ok': True, 'result': result}
        encoded = json.dumps(message, ensure_ascii=False, allow_nan=False)
    except Exception as exc:
        traceback.print_exc()
        encoded = json.dumps({'ok': False, 'error_type': type(exc).__name__, 'error': str(exc)}, ensure_ascii=False)
    Path(result_path).write_text(encoded, encoding='utf-8')
    # Normal process exit releases models, native allocations and caches.


if __name__ == '__main__':
    if len(sys.argv) != 3 or sys.argv[1] != '--worker':
        raise SystemExit('This internal worker is launched by app.py.')
    _worker_main(sys.argv[2])
