import importlib
import os
import re
import tempfile
import warnings

import torch
from torch.hub import download_url_to_file

from torch_fidelity.helpers import vprint

# Same as torch.hub.HASH_REGEX: extracts the sha256 prefix embedded in a checkpoint file name
HASH_REGEX = re.compile(r"-([a-f0-9]*)\.")


def _torch_jit_call(name, *args, **kwargs):
    # torch 2.16 removed `torch.jit.load`, `torch.jit.save` and `torch.jit.trace` from the public API (and `torch.load`
    # no longer dispatches TorchScript archives to `torch.jit.load`), while keeping the implementations; resolve the
    # entry point at call time to stay compatible with both.
    fn = getattr(torch.jit, name, None)
    if fn is None:
        module = "torch.jit._trace" if name == "trace" else "torch.jit._serialization"
        fn = getattr(importlib.import_module(module), name)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=DeprecationWarning)
        # a single call may also warn about the internals it delegates to, e.g. `torch.jit.trace_method`
        warnings.filterwarnings("ignore", category=FutureWarning, message=r"`torch\.jit\.\w+` is")
        return fn(*args, **kwargs)


def torch_jit_load(f, map_location="cpu"):
    return _torch_jit_call("load", f, map_location=map_location)


def torch_jit_save(module, f):
    return _torch_jit_call("save", module, f)


def torch_jit_trace(func, example_inputs):
    return _torch_jit_call("trace", func, example_inputs)


def torch_jit_load_from_url(url, file_name, map_location="cpu", progress=True, check_hash=False):
    # Same caching and hash verification as `torch.hub.load_state_dict_from_url`, but loads the downloaded file as a
    # TorchScript archive, which `torch.load` refuses to do since torch 2.16.
    model_dir = os.path.join(torch.hub.get_dir(), "checkpoints")
    os.makedirs(model_dir, exist_ok=True)
    cached_file = os.path.join(model_dir, file_name)
    if not os.path.exists(cached_file):
        hash_prefix = None
        if check_hash:
            r = HASH_REGEX.search(file_name)
            hash_prefix = r.group(1) if r else None
        download_url_to_file(url, cached_file, hash_prefix, progress=progress)
    return torch_jit_load(cached_file, map_location=map_location)


def torch_maybe_compile(module, dummy_input, verbose):
    out = module
    try:
        compiled = torch.compile(module)
        try:
            compiled(dummy_input)
            vprint(verbose, "Feature extractor compiled")
            setattr(out, "forward_pure", out.forward)
            setattr(out, "forward", compiled)
        except Exception:
            vprint(verbose, "Feature extractor compiled, but failed to run. Falling back to pure torch")
    except Exception as e:
        vprint(verbose, "Feature extractor compilation failed. Falling back to pure torch")
    return out


def torch_atomic_save(what, path):
    path = os.path.expanduser(path)
    path_dir = os.path.dirname(path)
    fp = tempfile.NamedTemporaryFile(delete=False, dir=path_dir)
    try:
        torch.save(what, fp)
        fp.close()
        os.rename(fp.name, path)
    finally:
        fp.close()
        if os.path.exists(fp.name):
            os.remove(fp.name)
