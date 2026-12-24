"""End-to-end rollout: LLM playing Wordle via the in-process Verifiers env.

Verifiers is in-process. The 2 tool methods (`guess`, `get_history`) live on
the WordleToolkit class. We auto-build OpenAI tool schemas from each method's
signature + docstring via `inspect`, then drive the loop manually.

Run:
    cd 00-environments-101/envs/wordle/verifiers
    uv sync
    uv run python rollout.py
"""
from __future__ import annotations

import inspect
import json
import os
import re
import sys
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

REPO_ROOT = Path(__file__).resolve().parents[3]
load_dotenv(REPO_ROOT / ".env")

from env import WordleToolkit  # noqa: E402

MODEL = os.environ.get("ROLLOUT_MODEL", "Qwen/Qwen3-Coder-480B-A35B-Instruct:together")
# MAX_TURNS counts valid guesses, Wordle's limit. A turn spent on get_history() or an invalid guess
# does not use one; MAX_EXTRA_TURNS caps those turns, so a model that never guesses still stops.
MAX_TURNS = int(os.environ.get("MAX_TURNS", "6"))
MAX_EXTRA_TURNS = int(os.environ.get("MAX_EXTRA_TURNS", "6"))
# Qwen3.5-9B reasons before guessing: 97% of its guessing turns fit in 2048 tokens (median ~220).
# Turns that never reach a guess run to any cap, so a higher one only costs compute.
MAX_COMPLETION_TOKENS = int(os.environ.get("MAX_COMPLETION_TOKENS", "2048"))
TEMPERATURE = float(os.environ.get("TEMPERATURE", "1.0"))
# Extra request fields for servers that need them, as JSON. transformers serve takes its sampling and
# stop settings from the model repo, and Qwen3.5-2B's has neither: it decodes greedily whatever the
# temperature, and stops only at <|endoftext|>, so a turn runs past its <|im_end|> into invented tool
# replies. For it, pass (248046 is <|im_end|>, 248044 <|endoftext|>):
#   ROLLOUT_EXTRA_BODY='{"generation_config": "{\\"do_sample\\": true, \\"top_k\\": 0, \\"top_p\\": 1.0, \\"eos_token_id\\": [248046, 248044]}"}'
EXTRA_BODY = json.loads(os.environ.get("ROLLOUT_EXTRA_BODY", "{}"))

# The rules, feedback legend and "always call the tool" instruction live in the guess() docstring
# in env.py, which is what training shows the model, so the prompt here only says what to do.
SYSTEM = """You are playing Wordle. Use `guess(word)` to submit a 5-letter word."""


def method_to_openai_tool(name, fn) -> dict:
    sig = inspect.signature(fn)
    # Match transformers' get_json_schema, which TRL uses in training: the description is the
    # whole docstring before "Args:", and each parameter's description comes from its Args line.
    doc = inspect.getdoc(fn) or ""
    description, _, args_block = doc.partition("Args:")
    description = description.strip()
    arg_docs = dict(re.findall(r"^\s*(\w+):\s*(.+)$", args_block, flags=re.M))
    properties: dict = {}
    required: list[str] = []
    for pname, p in sig.parameters.items():
        if pname == "self":
            continue
        ann = p.annotation
        json_type = "string"
        if ann is int:
            json_type = "integer"
        elif ann is float:
            json_type = "number"
        elif ann is bool:
            json_type = "boolean"
        properties[pname] = {"type": json_type, "description": arg_docs.get(pname, pname)}
        if p.default is inspect.Parameter.empty:
            required.append(pname)
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {"type": "object", "properties": properties, "required": required},
        },
    }


def discover_tools(toolkit) -> tuple[list[dict], dict]:
    """Find public methods on the toolkit instance, build schemas + dispatch table."""
    tools: list[dict] = []
    table: dict = {}
    for name, fn in inspect.getmembers(toolkit, predicate=inspect.ismethod):
        if name.startswith("_") or name in {"reset", "cleanup"}:
            continue
        tools.append(method_to_openai_tool(name, fn))
        table[name] = fn
    return tools, table


def main() -> int:
    if ":" in MODEL:
        token = os.environ.get("HF_TOKEN")
        if not token:
            sys.exit("HF_TOKEN missing")
        llm = OpenAI(api_key=token, base_url="https://router.huggingface.co/v1")
        provider = "hf-router"
    else:
        token = os.environ.get("OPENAI_API_KEY")
        if not token:
            sys.exit("OPENAI_API_KEY missing")
        llm = OpenAI(api_key=token)
        provider = "openai"

    toolkit = WordleToolkit()
    toolkit.reset()
    tools, table = discover_tools(toolkit)

    print("=" * 80)
    print(f"Verifiers env: in-process WordleToolkit (pure Python, no E2B)")
    print(f"Provider:      {provider}    Model: {MODEL}")
    print(f"Tools:         {list(table.keys())}")
    print("=" * 80)

    messages: list[dict] = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": "Start playing. Make your first guess."},
    ]

    def guesses_used() -> int:
        return len(toolkit._game.guesses) if toolkit._game else 0

    turn = 0
    while guesses_used() < MAX_TURNS:
        turn += 1
        if turn > MAX_TURNS + MAX_EXTRA_TURNS:
            print(f"[hit turn cap: {turn - 1} turns, {guesses_used()}/{MAX_TURNS} guesses]")
            break
        print(f"\n──── turn {turn} (guesses used: {guesses_used()}/{MAX_TURNS}) ────────────────────")
        r = llm.chat.completions.create(
            model=MODEL, messages=messages, tools=tools, max_completion_tokens=MAX_COMPLETION_TOKENS,
            temperature=TEMPERATURE, extra_body=EXTRA_BODY or None,
        )
        msg = r.choices[0].message
        # Servers that separate thinking from the reply (vLLM, transformers serve) put it here.
        reasoning = (msg.model_extra or {}).get("reasoning_content") or (msg.model_extra or {}).get("reasoning")
        if reasoning:
            print(f"[reasoning] {reasoning}")
        if msg.content:
            print(f"[assistant] {msg.content}")
        if not msg.tool_calls:
            # Same rule as training: a turn without a tool call ends the episode, and an unfinished
            # game scores 0. finish_reason tells a reply cut off at the token cap from one that
            # simply never called the tool.
            if r.choices[0].finish_reason == "length":
                print(f"[done] no tool call: cut off at {MAX_COMPLETION_TOKENS} tokens.")
            else:
                print("[done] no tool call: the model replied without calling a tool.")
            break
        messages.append(
            {
                "role": "assistant",
                "content": msg.content or "",
                "tool_calls": [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {"name": tc.function.name, "arguments": tc.function.arguments},
                    }
                    for tc in msg.tool_calls
                ],
            }
        )
        for tc in msg.tool_calls:
            name = tc.function.name
            try:
                args = json.loads(tc.function.arguments or "{}")
            except json.JSONDecodeError:
                args = {}
            print(f"[tool-call] {name}({args})")
            try:
                result = table[name](**args)
            except Exception as e:
                result = f"Tool error: {type(e).__name__}: {e}"
            text = result if isinstance(result, str) else json.dumps(result)
            print(f"[tool-result] {text}")
            messages.append(
                {"role": "tool", "tool_call_id": tc.id, "name": name, "content": text}
            )
            if any(s in text for s in ("Game over", "won", "🟩🟩🟩🟩🟩")):
                print(f"\n[done] game ended (reward={toolkit.reward}).")
                return 0

    print("\n" + "=" * 80)
    print(f"FINAL  reward={toolkit.reward}")
    print("=" * 80)
    return 0


if __name__ == "__main__":
    sys.exit(main())
