"""Run rollout.py N times on one fixed Wordle word and save every run as a log.

rollout.py itself is left unchanged: this pins the word by wrapping WordleToolkit.reset,
then calls rollout.main() once per run.

Run (from the verifiers folder):
    uv run python experiments/run_batch.py --answer night --runs 5

Writes to experiments/logs/<answer>_<timestamp>/:
    run_01.log ... run_NN.log   full transcript of each run
    summary.json                answer, guesses, outcome and reward per run
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import sys
import time
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
VERIFIERS = HERE.parent
REPO_ROOT = VERIFIERS.parents[3]
sys.path.insert(0, str(VERIFIERS))

# rollout.py looks for .env one folder below the repo root; load the real one first.
from dotenv import load_dotenv  # noqa: E402

load_dotenv(REPO_ROOT / ".env")

import openai  # noqa: E402

import env as env_module  # noqa: E402
import rollout  # noqa: E402


class Tee(io.TextIOBase):
    """Write to the console and a log file at once."""

    def __init__(self, *streams):
        self.streams = streams

    def write(self, s):
        for st in self.streams:
            st.write(s)
            st.flush()
        return len(s)


def pin_answer(answer: str, created: list):
    original_reset = env_module.WordleToolkit.reset

    def reset(self, *args, **kwargs):
        kwargs["answer"] = answer
        original_reset(self, *args, **kwargs)
        created.append(self)

    env_module.WordleToolkit.reset = reset


def outcome(game) -> str:
    if game is None:
        return "no_guess"
    if game.won:
        return "won"
    if game.done:
        return "lost"
    return "stopped_early"


def stop_reason(log_text: str) -> str | None:
    """Why a game that did not finish stopped, from the line rollout.py prints."""
    if "[done] no tool call: cut off" in log_text:
        return "cut_off"
    if "[done] no tool call: the model replied" in log_text:
        return "no_tool_call"
    if "[hit turn cap" in log_text:
        return "turn_cap"
    return None


HINT = " Start with a high-information word like 'crane'."

EMOJI_LEGEND = """Feedback symbols:
    🟩  letter is in the correct position
    🟨  letter is in the word but wrong position
    ⬛  letter is not in the word"""

TEXT_LEGEND = """Feedback comes back as one line per letter of your guess, numbered by position:
    correct position          the letter is in the word, in this spot
    in word, wrong position   the letter is in the word, but in another spot
    not in word               the letter is not in the word (for a repeated letter:
                              no further copies of it are in the word)"""

TEXT_LABELS = {"🟩": "correct position", "🟨": "in word, wrong position", "⬛": "not in word"}


def drop_hint():
    """Remove the 'start with crane' hint from the rollout's system prompt."""
    rollout.SYSTEM = rollout.SYSTEM.replace(HINT, "")  # no-op if rollout.py already dropped it


def use_text_feedback():
    """Show the model one plain-text line per letter in place of the emoji row.

    Experiment-only: wraps WordleGame.guess, so game.feedbacks (which the reward counts)
    still hold the emoji and the reward is computed exactly as before.
    """
    game_cls = env_module.WordleGame
    original_guess = game_cls.guess

    def guess(self, word):
        out = original_guess(self, word)
        emoji = out[:5]
        if len(emoji) == 5 and set(emoji) <= set(TEXT_LABELS) and self.guesses:
            g = self.guesses[-1]
            lines = [f"{i}. {g[i - 1].upper()} - {TEXT_LABELS[c]}" for i, c in enumerate(emoji, 1)]
            rest = out[5:].removeprefix(" — ")
            if self.won:
                rest += " You won!"  # rollout.py spots a win by "won" or five 🟩, gone in this format
            return f"Feedback for '{g}':\n" + "\n".join(lines) + f"\n{rest}"
        return out

    game_cls.guess = guess
    assert EMOJI_LEGEND in rollout.SYSTEM, "emoji legend not found in rollout.SYSTEM"
    rollout.SYSTEM = rollout.SYSTEM.replace(EMOJI_LEGEND, TEXT_LEGEND)
    env_module.WordleToolkit.guess.__doc__ = """Submit a 5-letter word guess to the Wordle game.

        The game replies with one line per letter of your guess, numbered by position:
        "correct position", "in word, wrong position", or "not in word".

        Args:
            word: A 5-letter English word guess.
        """


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--answer", required=True)
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--retries", type=int, default=3, help="retries per run on a provider 429")
    ap.add_argument("--no-hint", action="store_true", help="drop the 'start with crane' hint")
    ap.add_argument("--feedback", choices=["emoji", "text"], default="emoji")
    ap.add_argument("--tag", default="", help="extra label for the log folder name")
    args = ap.parse_args()

    if args.no_hint:
        drop_hint()
    if args.feedback == "text":
        use_text_feedback()
    has_hint = "crane" in rollout.SYSTEM  # read the prompt itself: rollout.py may have changed
    config = {"hint": has_hint, "feedback": args.feedback, "tag": args.tag}
    tag = ("hint" if has_hint else "nohint") + f"-{args.feedback}" + (f"-{args.tag}" if args.tag else "")

    answer = args.answer.lower()
    out_dir = HERE / "logs" / f"{answer}_{tag}_{datetime.now():%Y%m%d_%H%M%S}"
    out_dir.mkdir(parents=True)
    (out_dir / "system_prompt.txt").write_text(rollout.SYSTEM)

    created: list = []
    pin_answer(answer, created)
    summary = []

    for i in range(1, args.runs + 1):
        log_path = out_dir / f"run_{i:02d}.log"
        record = {"run": i, "log": log_path.name}
        for attempt in range(1, args.retries + 2):
            created.clear()
            with open(log_path, "w") as f, contextlib.redirect_stdout(Tee(sys.__stdout__, f)):
                print(f"### run {i}/{args.runs}  answer={answer}  attempt={attempt}")
                try:
                    rollout.main()
                    error = None
                except openai.RateLimitError as e:
                    error = f"429 rate limited: {e}"
                except Exception as e:  # keep going; record the failure
                    error = f"{type(e).__name__}: {e}"
                if error:
                    print(f"\n[error] {error}")
            if error and error.startswith("429") and attempt <= args.retries:
                print(f"[batch] run {i} hit a 429, retrying in 30s...", file=sys.__stdout__)
                time.sleep(30)
                continue
            break

        game = created[-1]._game if created else None
        record.update(
            {
                "attempts": attempt,
                "error": error,
                "outcome": outcome(game) if not error else "error",
                "stop_reason": stop_reason(log_path.read_text()) if not error else None,
                "guesses": list(game.guesses) if game else [],
                "feedback": list(game.feedbacks) if game else [],
                "reward": round(game.reward, 3) if game else 0.0,
            }
        )
        summary.append(record)

    result = {"answer": answer, "model": rollout.MODEL, "config": config, "runs": summary}
    (out_dir / "summary.json").write_text(json.dumps(result, indent=2, ensure_ascii=False))

    print("\n" + "=" * 80)
    print(f"answer={answer}   model={rollout.MODEL}   config={config}")
    for r in summary:
        why = f" ({r['stop_reason']})" if r.get("stop_reason") else ""
        print(f"run {r['run']}: {r['outcome'] + why:<28} reward={r['reward']:<6} guesses={r['guesses']}")
    print(f"logs: {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
