"""Check that ShotSpot can use ASU CreateAI as its answer writer, with YOUR token.

The CreateAI client was written from the public docs (https://docs.aiml.asu.edu) and tested with a
fake HTTP session; this script is the one-time live verification. It only ever sends the tiny
fictional demo corpus and a one-line ping, never your project data.

    export CREATEAI_API_KEY=...        # a *service token* for your CreateAI project (keep it secret)
    python scripts/createai_check.py                          # 1. list models  2. tiny completion
    python scripts/createai_check.py --model aws/claude4_sonnet --e2e        # + /ask on the demo corpus
    python scripts/createai_check.py --json-mode schema --e2e # try response_format instead of prompt JSON

Costs: a handful of short requests, counted against your CreateAI project's quota.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dotenv import load_dotenv  # noqa: E402

load_dotenv(PROJECT_ROOT / ".env")

from app.backend.rag.generation import ANSWER_SCHEMA, CreateAILLM, LLMError  # noqa: E402

DEMO_QUESTIONS = [
    ("answerable", "Where did the rover land and why was that site chosen?"),
    ("unanswerable", "What is the capital of France?"),
    ("indirect injection in the corpus", "What does the pizza recipe say about calories?"),
]


def list_models(llm: CreateAILLM) -> list[str]:
    import requests

    resp = requests.get(
        f"{llm.base_url}/models", headers={"Authorization": f"Bearer {llm._api_key}"}, timeout=30
    )
    print(f"GET {llm.base_url}/models -> HTTP {resp.status_code}")
    if resp.status_code != 200:
        return []
    ids = sorted(m.get("id", "") for m in resp.json().get("data", []))
    print(f"{len(ids)} models available to this token. Anthropic ones:")
    for model_id in ids:
        if "claude" in model_id.lower() or "anthropic" in model_id.lower():
            print("  ", model_id)
    return ids


def tiny_completion(llm: CreateAILLM) -> bool:
    print(f"\nPing with model {llm.model!r} (json-mode={llm.json_mode}) ...")
    try:
        result = llm.complete_json(
            system="Follow the output format exactly.",
            user='<question>Say hello.</question><evidence><moment id="M1">hello world</moment></evidence>',
            schema=ANSWER_SCHEMA,
            max_tokens=300,
        )
    except LLMError as exc:
        print(f"  FAILED: {exc}")
        return False
    print(f"  OK  model={result.model} tokens in/out={result.input_tokens}/{result.output_tokens}")
    print(f"  parsed JSON keys: {sorted(result.data)}")
    return True


def end_to_end(llm: CreateAILLM) -> bool:
    os.environ["SHOTSPOT_DEMO"] = "1"
    os.environ["RATE_LIMIT_ENABLED"] = "0"
    from fastapi.testclient import TestClient

    import app.backend.api as api
    from app.backend.rag.routes import runtime

    runtime.llm = llm
    client = TestClient(api.app)
    ok = True
    print("\nEnd-to-end /ask over the fictional demo corpus:")
    for label, question in DEMO_QUESTIONS:
        data = client.post("/ask", json={"question": question}).json()
        g = data["grounding"]
        print(f"- [{label}] {question}")
        print(
            f"    mode={data['answer_mode']} verdict={g.get('verdict')} fallback={data.get('fallback_reason')} "
            f"removed={len(g.get('removed', []))}"
        )
        print(f"    answer: {data['answer'][:160]}")
        if label == "answerable" and data["answer_mode"] != "generative":
            ok = False
    print("\n(generative = the CreateAI model wrote it and every sentence passed verification;")
    print(" extractive + a fallback reason = the call failed or was rejected and quotes were used instead.)")
    return ok


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", help="model id, e.g. aws/claude4_sonnet (default: CREATEAI_MODEL or the built-in default)")
    parser.add_argument("--base-url", help="default https://api-main.aiml.asu.edu/v1 (a token only works in its own environment)")
    parser.add_argument("--json-mode", choices=("prompt", "schema"), help="how JSON is requested (default: prompt)")
    parser.add_argument("--e2e", action="store_true", help="also run /ask end to end on the demo corpus")
    args = parser.parse_args()

    if not os.environ.get("CREATEAI_API_KEY"):
        print("CREATEAI_API_KEY is not set (put it in .env or export it). Nothing was sent.")
        return 2
    llm = CreateAILLM(model=args.model, base_url=args.base_url, json_mode=args.json_mode)
    print(f"Using {llm!r}")
    ids = list_models(llm)
    if ids and llm.model not in ids:
        print(f"\nWARNING: {llm.model!r} is not in this token's model list; pick one above with --model.")
    ok = tiny_completion(llm)
    if ok and args.e2e:
        ok = end_to_end(llm)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
