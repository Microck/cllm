"""Shim for backward compatibility with scripts.cllm_slice_gguf.

The implementation is modularized in `swarm.scripts.cllm_slice_gguf`.
"""

from swarm.scripts.cllm_slice_gguf import *

if __name__ == "__main__":
    import sys
    from swarm.scripts.cllm_slice_gguf import main
    main()
