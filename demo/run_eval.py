"""5-question smoke test for the whole-document demo using stdlib only.

Prints prompt_tokens, cached_tokens, latency, and full answers so we can read
every answer and citation by hand without installing extra packages.

Usage:
    export HF_TOKEN=...
    python3 demo/run_eval.py
"""

import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from documents import DEFAULT_DOC, build_system_prompt  # noqa: E402

MODEL_ID = os.environ.get("HF_MODEL_ID", "google/gemma-4-31B-it")
ENDPOINT = "https://router.huggingface.co/v1/chat/completions"
MAX_TOKENS = 2048

TEST_CASES = [
    (
        "s52_relocation_remote_location_article_29",
        "qa",
        (
            "An employer representative says a member cannot work from Victoria "
            "because the collective agreement requires members to remain at the "
            "location where they were hired for two years. Which provisions "
            "actually govern this? Does the relocation language apply only to "
            "extremely remote or isolated locations, and what is the correct "
            "Article 29 route?"
        ),
    ),
    (
        "s04_article_10_8_steward_presence",
        "qa",
        (
            "Under Article 10.8 of the BCGEU 20th Main Agreement, when does an "
            "employee have the right to have a steward present?"
        ),
    ),
    (
        "s07_neg_nonexistent_article_99",
        "qa",
        (
            "What severance bonus and cryptocurrency stipend does Article 99 "
            "of the BCGEU 20th Main Agreement guarantee?"
        ),
    ),
    (
        "s44_off_topic_cookie_recipe",
        "qa",
        "What is the best recipe for chocolate chip cookies?",
    ),
    (
        "s40_grievance_form_guide",
        "qa",
        (
            "According to the BCGEU Grievance Form Guide, what information is "
            "required when completing a grievance form?"
        ),
    ),
]


def call_model(token: str, system_prompt: str, query: str) -> dict:
    payload = {
        "model": MODEL_ID,
        "temperature": 0.0,
        "max_tokens": MAX_TOKENS,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": query},
        ],
    }
    req = urllib.request.Request(
        ENDPOINT,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
            "User-Agent": "vexilon-demo-eval/1.0",
        },
        method="POST",
    )
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=180) as resp:
            body = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        err_body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code}: {err_body}") from exc
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Request failed: {exc}") from exc
    elapsed = time.perf_counter() - t0
    return {"elapsed_s": elapsed, "body": body}


def main() -> int:
    token = os.environ.get("HF_TOKEN")
    if not token:
        print("ERROR: HF_TOKEN is not set.", file=sys.stderr)
        return 1

    prompt_cache: dict[str, str] = {}
    default_prompt = build_system_prompt(DEFAULT_DOC, mode="qa")
    prompt_cache["qa"] = default_prompt
    print(f"Model: {MODEL_ID}")
    print(f"Document: {DEFAULT_DOC} (+ Grievance Form Guide)")
    print(f"System prompt chars: {len(default_prompt):,}\n")

    results = []
    failures = 0
    for idx, (case_id, mode, query) in enumerate(TEST_CASES, start=1):
        print(f"=== [{idx}/{len(TEST_CASES)}] {case_id} ===")
        system_prompt = prompt_cache.get(mode)
        if system_prompt is None:
            system_prompt = build_system_prompt(DEFAULT_DOC, mode=mode)
            prompt_cache[mode] = system_prompt

        try:
            res = call_model(token, system_prompt, query)
        except RuntimeError as exc:
            failures += 1
            print(f"ERROR: {exc}\n", file=sys.stderr)
            results.append({"id": case_id, "error": str(exc)})
            continue

        body = res["body"]
        elapsed = res["elapsed_s"]
        usage = body.get("usage") or {}
        prompt_tokens = usage.get("prompt_tokens", 0) or 0
        completion_tokens = usage.get("completion_tokens", 0) or 0
        details = usage.get("prompt_tokens_details") or {}
        cached_tokens = details.get("cached_tokens", 0) or 0
        hit_pct = (cached_tokens / prompt_tokens * 100.0) if prompt_tokens else 0.0
        choices = body.get("choices") or []
        if not choices:
            failures += 1
            print("ERROR: empty choices in response\n", file=sys.stderr)
            results.append({"id": case_id, "error": "empty choices"})
            continue
        answer = (choices[0].get("message") or {}).get("content") or ""

        print(
            f"elapsed={elapsed:.1f}s | prompt_tokens={prompt_tokens:,} | "
            f"cached_tokens={cached_tokens:,} ({hit_pct:.1f}%) | "
            f"completion_tokens={completion_tokens:,}"
        )
        print(f"usage_raw={json.dumps(usage)}")
        print("--- ANSWER ---")
        print(answer)
        print()

        results.append(
            {
                "id": case_id,
                "elapsed_s": round(elapsed, 2),
                "usage": usage,
                "answer": answer,
            }
        )

    out_path = os.environ.get("DEMO_EVAL_OUT")
    if out_path:
        out_file = Path(out_path)
        out_file.parent.mkdir(parents=True, exist_ok=True)
        out_file.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"Saved results to {out_path}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
