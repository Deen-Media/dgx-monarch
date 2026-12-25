"""Read a test's attention function the way one of the decoder's own package is read."""
from dgx_monarch.vae_decode_census import attention_digest
from dgx_monarch.vae_decode_reads import top


def own_digest(fn):
    """``attention_digest`` with the function's package as the decoder's, so what it reads decides the answer."""
    return attention_digest(fn, frozenset({top(getattr(fn, "__globals__", {}).get("__name__", ""))}))
