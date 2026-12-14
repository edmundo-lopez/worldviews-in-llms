"""A vLLM OpenAI-compatible server on Modal, for base vs post-trained PI-18 pairs.

Serves any HF checkpoint at full precision (bf16) on a Modal GPU, with both
`/v1/completions` (plain-text transcript) and `/v1/chat/completions` (the post-trained
model's own chat template). Weights are cached in a Modal Volume, so each model downloads once.

One deployed app per checkpoint, chosen by the MODEL key at deploy time:

    MODEL=gemma2-27b-base uv run --with modal modal deploy src/worldviews/modal_vllm.py
    MODEL=gemma2-27b-it   uv run --with modal modal deploy src/worldviews/modal_vllm.py

The app is named `pi18-vllm-{key}`; its URL is printed by deploy and follows
https://{workspace}--pi18-vllm-{key}-serve.modal.run. Requests need `MODAL_VLLM_KEY`
(from .env) as the bearer token. Containers scale to zero after SCALEDOWN seconds idle;
`modal app stop pi18-vllm-{key}` takes one down for good.
"""
import os
import subprocess

import modal

from worldviews.modal_route import MODELS  # the key -> (repo, GPU) table, shared with the runners

KEY = os.environ.get("MODEL", "gemma2-27b-base")  # baked into the image, so the container agrees
REPO, GPU = MODELS[KEY]
PORT, MAX_LEN, SCALEDOWN = 8000, 4096, 10 * 60

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("vllm==0.35.0", "huggingface_hub[hf_transfer]")
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "1", "MODEL_REPO": REPO, "MODEL": KEY})
    .add_local_python_source("worldviews")
)
hf_cache = modal.Volume.from_name("pi18-hf-cache", create_if_missing=True)
vllm_cache = modal.Volume.from_name("pi18-vllm-cache", create_if_missing=True)
# The bearer key travels with the deploy; nothing is stored as a named Modal secret.
auth = modal.Secret.from_dict({"VLLM_API_KEY": os.environ.get("MODAL_VLLM_KEY", ""),
                               # for gated repos (Gemma, Llama): the token must have accepted the licence
                               "HF_TOKEN": os.environ.get("HF_API_KEY", "")})

app = modal.App(f"pi18-vllm-{KEY}")


@app.function(image=image, gpu=GPU, secrets=[auth], scaledown_window=SCALEDOWN,
              timeout=60 * 60, volumes={"/root/.cache/huggingface": hf_cache,
                                        "/root/.cache/vllm": vllm_cache})
@modal.concurrent(max_inputs=64)
@modal.web_server(port=PORT, startup_timeout=30 * 60)
def serve():
    assert os.environ["VLLM_API_KEY"], "set MODAL_VLLM_KEY in .env before deploying"
    cmd = ["vllm", "serve", os.environ["MODEL_REPO"], "--host", "0.0.0.0", "--port", str(PORT),
           "--dtype", "bfloat16", "--max-model-len", str(MAX_LEN),
           "--max-logprobs", "20", "--trust-remote-code"]
    subprocess.Popen(cmd)
