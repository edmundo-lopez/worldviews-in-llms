"""Which Modal vLLM app serves which checkpoint, and how a PI-18 runner reaches it.

Shared by modal_vllm.py (deploy side) and the runners (client side), which take
`modal:{key}` as their MODEL argument. The URL template and bearer key come from .env:
MODAL_VLLM_URL (with a `{key}` placeholder, ending in /v1) and MODAL_VLLM_KEY.
"""
import os

# key -> (HF repo, GPU), served in bf16. Gemma 2 27B base and its post-trained -it release
# (SFT + RLHF + merging). Gated: the HF token sent with the deploy must have accepted
# Google's licence.
MODELS = {
    "gemma2-27b-base": ("google/gemma-2-27b", "H100"),
    "gemma2-27b-it": ("google/gemma-2-27b-it", "H100"),
}
# Per-key chat-template arguments for the post-trained arm (none needed for Gemma).
CHAT_KWARGS: dict[str, dict] = {}


def route(model: str):
    """`modal:{key}` -> (repo, base_url, api_key, slug, extra_body); None for any other model."""
    if not model.startswith("modal:"):
        return None
    key = model.split(":", 1)[1]
    repo = MODELS[key][0]
    url = os.environ["MODAL_VLLM_URL"].format(key=key)
    extra = {"chat_template_kwargs": CHAT_KWARGS[key]} if key in CHAT_KWARGS else {}
    return repo, url, os.environ["MODAL_VLLM_KEY"], key, extra
