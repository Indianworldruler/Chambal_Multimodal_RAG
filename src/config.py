from contextlib import contextmanager
from pathlib import Path
from functools import lru_cache
import hashlib
import os
import tempfile

ROOT = Path(__file__).resolve().parents[1]
PDF = ROOT / 'manuals' / '98383809_0515_KPL, KWM_SI_GB_Internet.pdf'
DATA = ROOT / 'dataset/evaluation_dataset.csv'
STORE = ROOT / 'storage'
MODELS = STORE / 'models'
RESULTS = ROOT / 'results'
REPOS = {'text': 'sentence-transformers/all-MiniLM-L6-v2',
         'clip': 'openai/clip-vit-base-patch32',
         'writer': 'Qwen/Qwen2.5-0.5B-Instruct',
         'vision': 'HuggingFaceTB/SmolVLM-500M-Instruct'}


@lru_cache(maxsize=2)
def digest(size, mtime):
    return hashlib.sha256(PDF.read_bytes()).hexdigest()[:16]


def corpus():
    if not PDF.is_file():
        raise RuntimeError(f'Manual missing. Restore {PDF.name} in manuals/.')
    stat = PDF.stat()
    return STORE / ('v1-' + digest(stat.st_size, stat.st_mtime_ns))


def atomic(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        tmp.write(data)
    os.replace(tmp.name, path)


def model_ready(key):
    return (MODELS / key / 'ready.txt').is_file()



@contextmanager
def exclusive(path):
    """Single local writer on macOS or Linux. The OS releases locks on process exit."""
    import fcntl
    with path.open('a+') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError('Another process is already working on this operation.') from exc
        try:
            yield
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)
