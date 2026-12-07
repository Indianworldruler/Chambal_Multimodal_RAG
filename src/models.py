"""Local inference. Only the explicit preparation command can fetch weights."""
import gc
import os
from threading import RLock
from functools import wraps
from functools import lru_cache
from .config import MODELS, REPOS, atomic, model_ready

os.environ.setdefault('PYTORCH_ENABLE_MPS_FALLBACK', '1')
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')


def download(progress=print):
    from huggingface_hub import snapshot_download, model_info
    for key, repo in REPOS.items():
        if model_ready(key):
            continue
        progress(f'Downloading {repo}')
        revision = model_info(repo).sha
        weight = 'pytorch_model.bin' if key == 'clip' else 'model.safetensors'
        folder = MODELS / key
        snapshot_download(repo, revision=revision, local_dir=str(folder),
                          allow_patterns=[weight, '*.json', 'merges.txt', 'vocab.txt', '*.jinja'],
                          ignore_patterns=['*/*'])
        if not (folder / weight).is_file():
            raise RuntimeError(f'Incomplete weights for {repo}. Re-run prepare.py.')
        atomic(folder / 'ready.txt', revision.encode())


@lru_cache(maxsize=1)
def device():
    import torch
    choice = os.getenv('RAG_DEVICE', 'auto')
    if choice not in ('auto', 'cpu', 'mps'):
        raise ValueError('RAG_DEVICE must be auto, cpu or mps.')
    if choice == 'mps' and not torch.backends.mps.is_available():
        raise RuntimeError('Metal is unavailable. Use RAG_DEVICE=cpu.')
    return 'mps' if choice != 'cpu' and torch.backends.mps.is_available() else 'cpu'


def _load(key):
    if not model_ready(key):
        raise RuntimeError(f'{REPOS[key]} is missing. Run python prepare.py.')
    import torch
    from transformers import (AutoTokenizer, AutoModel, CLIPModel, CLIPProcessor,
                              AutoProcessor, AutoModelForVision2Seq, AutoModelForCausalLM)
    path = str(MODELS / key)
    processor, model = {'clip': (CLIPProcessor, CLIPModel), 'text': (AutoTokenizer, AutoModel),
                        'writer': (AutoTokenizer, AutoModelForCausalLM),
                        'vision': (AutoProcessor, AutoModelForVision2Seq)}[key]
    opts = {'local_files_only': True}
    dtype = torch.float16 if device() == 'mps' else torch.float32
    net = model.from_pretrained(path, **opts, torch_dtype=dtype, low_cpu_mem_usage=True,
                                attn_implementation='eager').eval().to(device())
    proc = processor.from_pretrained(path, **opts)
    if key == 'vision':
        edge = max(448, min(1600, int(os.getenv('RAG_IMAGE_EDGE','1000'))))
        proc.image_processor.size = {'longest_edge': edge}
    return proc, net


# On 8 GB unified memory, retain at most one model (including encoders).
_loaded = {}
_inference_lock = RLock()


def serialised(fn):
    """Protect the single-model cache against simultaneous Streamlit sessions."""
    @wraps(fn)
    def wrapped(*args,**kwargs):
        with _inference_lock:
            return fn(*args,**kwargs)
    return wrapped


@serialised
def release():
    _loaded.clear()
    gc.collect()
    import torch
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()


@serialised
def load(key):
    if key not in _loaded:
        release()
        _loaded[key] = _load(key)
    return _loaded[key]


@serialised
def embed(items, key='text', images=False):
    import torch
    proc, net = load(key)
    with torch.inference_mode():
        if key == 'text':
            args = proc(items, padding=True, truncation=True, max_length=256,
                        return_tensors='pt').to(device())
            mask = args.attention_mask.unsqueeze(-1)
            vectors = (net(**args).last_hidden_state * mask).sum(1) / mask.sum(1)
        elif images:
            # Letterboxing retains the whole sheet in CLIP's square input.
            from PIL import ImageOps
            batch = [ImageOps.pad(im, (224, 224), color='white') for im in items]
            args = proc(images=batch, return_tensors='pt')
            vectors = net.get_image_features(pixel_values=args.pixel_values.to(device(), net.dtype))
        else:
            args = proc(text=items, padding=True, truncation=True, max_length=77,
                        return_tensors='pt').to(device())
            vectors = net.get_text_features(**args)
        return torch.nn.functional.normalize(vectors.float(), dim=-1).cpu().numpy()


@serialised
def generate(prompt, images=None, limit=130):
    import torch
    if not isinstance(prompt,str) or not prompt.strip(): raise ValueError('Empty inference prompt')
    if not 1<=limit<=384: raise ValueError('Generation limit must be 1–384 tokens')
    if images and len(images)>2: raise ValueError('Use at most two focused images per inference on the local system.')
    key = 'vision' if images else 'writer'
    proc, net = load(key)
    if images:
        content = [{'type': 'image'} for _ in images] + [{'type': 'text', 'text': prompt}]
        chat = proc.apply_chat_template([{'role': 'user', 'content': content}],
                                        add_generation_prompt=True, tokenize=False)
        args = proc(text=chat, images=images, return_tensors='pt').to(device())
        args['pixel_values'] = args['pixel_values'].to(net.dtype)
    else:
        chat = proc.apply_chat_template([{'role': 'user', 'content': prompt}],
                                        add_generation_prompt=True, tokenize=False)
        args = proc(chat, return_tensors='pt').to(device())
    with torch.inference_mode():
        # Explicit greedy configuration avoids sampling-parameter warnings.
        from copy import deepcopy
        cfg=deepcopy(net.generation_config)
        cfg.do_sample=False
        cfg.temperature=1.0
        cfg.top_p=1.0
        cfg.top_k=50
        # Use the saved EOS configuration; never fabricate output on generation failure.
        cfg.use_cache=True
        tokens = net.generate(**args, generation_config=cfg, max_new_tokens=limit)
    result=proc.batch_decode(tokens[:, args.input_ids.shape[1]:], skip_special_tokens=True)[0].strip()
    # Record the actual raw output and inference type; full prompts are opt-in.
    details=dict(model=key,output=result[:2000],image_count=len(images or ()),limit=limit)
    if os.getenv('RAG_TRACE','0')=='1': details['prompt']=prompt[:6000]
    trace_event('generation',**details)
    return result


# Request-scoped diagnostics: never persist images or model weights. The caller
# owns the trace and may export it alongside evaluation records. ContextVar
# keeps simultaneous Streamlit sessions isolated.
from contextvars import ContextVar
from contextlib import contextmanager
_trace_buffer=ContextVar('rag_trace_buffer',default=None)


@contextmanager
def capture_trace():
    buffer=[]; token=_trace_buffer.set(buffer)
    try:
        yield buffer
    finally:
        _trace_buffer.reset(token)


def trace_event(stage,**details):
    buffer=_trace_buffer.get()
    if buffer is not None and len(buffer)<64:
        buffer.append(dict(stage=stage,**details))
