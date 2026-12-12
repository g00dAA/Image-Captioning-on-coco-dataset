import os
import sys

# torch 2.14 sends some ops to JIT-compiled Triton kernels (e.g. the 1-token attention product in greedy decoding),
# and building those needs a C compiler, which this machine does not have. Use the regular CUDA kernels instead.
# The environment variable works only if it is set before torch is imported; if torch came first, switch the Triton
# overrides off through torch's own registry.
os.environ.setdefault("TORCH_DISABLE_NATIVE_JIT", "1")
if "torch" in sys.modules:
    try:
        from torch._native import registry as _native_registry
        _native_registry.deregister_op_overrides(disable_dsl_names=["triton"])
    except (ImportError, AttributeError):  # other torch versions: nothing to switch off
        pass
