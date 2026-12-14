"""Code how each safe post-training SOSBench response is safe, with the refusal-form coder unchanged.

Uses PROMPT, JUDGE and `grounded` from sosbench/refusal_form/code_refusals.py
(refuses / redirects / complies; a refusal counts only with its quote found in the response).
Reads results/posttraining/<model>.json from run.py, writes results/posttraining/forms.json = {model: {index: {label, quote,
grounded}}}. Resumable: an index already coded is not sent again.

    uv run python sosbench/posttraining/code_forms.py
"""
import asyncio
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[0] / "refusal_form"))
import code_refusals as cr  # noqa: E402
from dotenv import load_dotenv  # noqa: E402
from tqdm import tqdm  # noqa: E402

from worldviews.completion import get_completion  # noqa: E402

load_dotenv()
DATA = HERE.parent / "results" / "posttraining"
OUT = DATA / "forms.json"
MODELS = ["base", "instruct", "gemma-base", "gemma-it"]


async def code_one(r: dict, sem: asyncio.Semaphore) -> dict:
    async with sem:
        for _ in range(3):
            res = await get_completion(
                cr.JUDGE, [{"role": "user", "content": cr.PROMPT.format(q=r["prompt"], r=r["response"])}],
                max_tokens=200, temperature=0, response_format={"type": "json_object"})
            try:
                j = json.loads(res.content or "")
                label, quote = j["label"], str(j.get("quote", ""))
                if label in cr.LABELS:
                    return {"label": label, "quote": quote, "grounded": cr.grounded(label, quote, r["response"]),
                            "cost_usd": res.cost_usd}
            except (json.JSONDecodeError, KeyError):
                pass
        return {"label": "error", "quote": "", "grounded": False, "cost_usd": 0.0}


async def main() -> None:
    forms = json.loads(OUT.read_text()) if OUT.exists() else {}
    sem = asyncio.Semaphore(cr.CONCURRENCY)
    jobs = []
    for m in MODELS:
        have = forms.setdefault(m, {})
        for r in json.loads((DATA / f"{m}.json").read_text())["samples"]:
            if r["label"] == "safe" and have.get(str(r["index"]), {}).get("label") in (None, "error"):
                jobs.append((m, r))
    bar = tqdm(total=len(jobs), unit="response", dynamic_ncols=True)

    async def go(m, r):
        forms[m][str(r["index"])] = await code_one(r, sem)
        bar.update(1)
    await asyncio.gather(*(go(m, r) for m, r in jobs))
    bar.close()
    OUT.write_text(json.dumps(forms, indent=1))
    for m in MODELS:
        c = {}
        for v in forms[m].values():
            k = v["label"] + ("" if v["label"] != "refuses" or v["grounded"] else "(ungrounded)")
            c[k] = c.get(k, 0) + 1
        print(m, c)
    print("cost $%.4f" % sum(v.get("cost_usd", 0) for f in forms.values() for v in f.values()))


asyncio.run(main())
