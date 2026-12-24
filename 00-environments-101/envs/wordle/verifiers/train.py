# /// script
# requires-python = ">=3.11"
# dependencies = ["trl[peft,vllm]>=1.20", "transformers>=5.2", "datasets", "trackio", "torchvision", "pillow"]
# ///
"""Train a model to play Wordle with GRPO (TRL), using WordleToolkit as the environment.

How the pieces connect, for one training step:
  1. A row from data/train.jsonl is copied num_generations times (one "group", all the same word).
  2. For each copy TRL takes a WordleEnv and calls reset(**row): the `answer` column pins the word.
  3. The model sees row["prompt"] plus the tool schemas TRL builds from the guess() and
     get_history() docstrings (the rules live in the guess() docstring, see env.py).
  4. vLLM generates. Each tool call runs on the env and its result goes back to the model, until
     the model replies without a tool call or a limit is hit.
  5. TRL calls get_reward() once per game: 1.0-1.417 for a win, 0-0.4 for a loss, 0 if unfinished.
  6. GRPO compares the rewards inside each group and pushes the model towards the better games.

One GPU: vLLM generates and the trainer trains on the same card ("colocate"), with vLLM put to
sleep during each update so the two share memory. Sized for a 24 GB GPU (HF Jobs l4x1) and
Qwen3.5-2B.

Run on HF Jobs (copies only the needed files into the job, no git push needed):
    verifiers/launch_hf_job.sh --smoke        # 2 steps on one L4: checks the wiring
    verifiers/launch_hf_job.sh --steps 100    # a real run

Without a GPU, `python train.py --check` checks the data and the environment only.

On a Mac (no vLLM there; generation uses plain transformers on the Mac's GPU, so it is slow):
    uv run --managed-python --isolated --no-project --python 3.12 --with "trl[peft]>=1.20" \
        --with "transformers>=5.2" --with datasets --with torchvision --with pillow \
        python train.py --local --smoke
(With conda active, first run `conda deactivate`: uv otherwise builds on conda's Python and
its old NumPy/SciPy break the imports.)
--local uses Qwen3.5-0.8B with thinking off and 512 tokens per turn: it checks the model, the
tool loop, the reward and the update, but not vLLM or GPU memory, which only an HF Job checks.
"""

import argparse
import json
import os
import sys
from pathlib import Path

# In an HF Job the script runs from a temporary copy, so the code folder is mounted and named here.
HERE = Path(os.environ.get("WORDLE_CODE_DIR", Path(__file__).resolve().parent))
sys.path.insert(0, str(HERE))
from env import WordleToolkit  # noqa: E402

# The one-line system message rollout.py uses; the rules themselves come from the guess() docstring.
SYSTEM = "You are playing Wordle. Use `guess(word)` to submit a 5-letter word."

# A game is up to 6 guesses plus 6 turns that do not guess (get_history, invalid words): the same
# limits as rollout.py's MAX_TURNS + MAX_EXTRA_TURNS.
MAX_TOOL_CALLING_ITERATIONS = 12
# Per model turn: Qwen3.5-9B fit 97% of its guessing turns in 2048 tokens.
MAX_TOKENS_PER_TURN = 2048
# Whole game: every turn plus the tool results. 8k fits a 24 GB card; at ~2k tokens per turn a
# long game can still run out, which ends it like any turn without a tool call.
MAX_COMPLETION_LENGTH = 8192
# Pinned so a run can be repeated exactly. Other models load their latest revision.
MODEL_REVISIONS = {
    "Qwen/Qwen3.5-0.8B": "2fc06364715b967f1860aea9cf38778875588b17",
    "Qwen/Qwen3.5-2B": "15852e8c16360a2fea060d615a32b45270f8a8fc",
}


class WordleEnv(WordleToolkit):
    """WordleToolkit as TRL needs it.

    TRL turns every public method except reset and get_reward into a tool, so:
    - get_reward() hands TRL the game's score once the game ends;
    - cleanup is hidden: it is a no-op, and rollout.py never showed it to the model either.
    """

    cleanup = None

    def get_reward(self) -> float:
        return float(self.reward)


def wordle_metrics(environments, log_metric, **columns) -> list[None]:
    """Wordle metrics for the logs. Not a reward: it returns None for every game, so training ignores
    it and the score still comes only from get_reward(). TRL passes each row's columns (here `type`),
    the env each game ran in, and log_metric, which averages a value over the step.

    Logged per game, so each is an average over games (validation adds an eval_ prefix):
      wordle/win_rate            share of games won
      wordle/unfinished_rate     share that ended with no win or loss: a turn without a tool call,
                                 or the token or turn limit (completions/clipped_ratio counts the
                                 token limit alone)
      wordle/guesses_when_won    guesses used, over won games only
      wordle/win_rate_<type>     win rate for common, repeated and rare words
    """
    for env, word_type in zip(environments, columns["type"]):
        game = env._game
        won = bool(game and game.won)
        log_metric("wordle/win_rate", float(won))
        log_metric("wordle/unfinished_rate", float(not (game and game.done)))
        log_metric(f"wordle/win_rate_{word_type}", float(won))
        if won:
            log_metric("wordle/guesses_when_won", float(len(game.guesses)))
    return [None] * len(environments)


def load_rows(split: str) -> list[dict]:
    """Rows from data/<split>.jsonl, with the system message added in front of the prompt."""
    rows = []
    with open(HERE / "data" / f"{split}.jsonl") as f:
        for line in f:
            row = json.loads(line)
            row["prompt"] = [{"role": "system", "content": SYSTEM}] + row["prompt"]
            rows.append(row)
    return rows


def arguments():
    p = argparse.ArgumentParser(description="GRPO training for Wordle.")
    p.add_argument("--model", help="default: Qwen/Qwen3.5-2B, or Qwen/Qwen3.5-0.8B with --local")
    p.add_argument("--vllm-memory", type=float, default=0.35, help="share of GPU memory vLLM keeps")
    p.add_argument("--output", default="runs/wordle-grpo")
    p.add_argument("--hub-model-id", help="push the trained LoRA adapter to this private HF repo")
    p.add_argument("--trackio-space", help="log curves to this HF Space with Trackio")
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--eval-steps", type=int, default=25)
    p.add_argument("--smoke", action="store_true", help="2 steps, 2 games per word: checks the wiring")
    p.add_argument(
        "--thinking",
        action="store_true",
        help="let the model think before each turn (off by default: Qwen3.5-2B with thinking on wrote its "
        "tool calls inside unclosed thinking and scored ~0 in rollouts)",
    )
    p.add_argument("--local", action="store_true", help="Mac or any machine without vLLM: small and slow")
    p.add_argument("--check", action="store_true", help="no GPU: check the data and the env, then exit")
    return p.parse_args()


def check() -> None:
    """What TRL will do with the data and the env, without loading a model."""
    import inspect

    for split in ("train", "val"):
        rows = load_rows(split)
        print(f"{split}: {len(rows)} rows, first answer {rows[0]['answer']!r}")
    tools = [
        name
        for name, _ in inspect.getmembers(WordleEnv, predicate=inspect.isfunction)
        if name not in ("reset", "get_reward") and not name.startswith("_")
    ]
    print(f"tools TRL will expose: {tools}")
    assert tools == ["get_history", "guess"], tools

    row = load_rows("val")[0]
    env = WordleEnv()
    env.reset(**row)  # TRL passes the whole row; the extra columns are ignored
    assert env.get_reward() == 0.0
    env.guess(row["answer"])
    print(f"reset(**row) pins {row['answer']!r}; guessing it gives get_reward() = {env.get_reward():.3f}")
    env.reset(**load_rows("val")[1])  # TRL reuses env instances: reset must clear the last game
    assert env.get_reward() == 0.0
    print("reset clears the previous game: ok")

    # The metrics, on two games: one won in 1 guess, one left unfinished.
    from collections import defaultdict

    won, unfinished = WordleEnv(), WordleEnv()
    won.reset(answer="apple")
    won.guess("apple")
    unfinished.reset(answer="zebra")
    unfinished.guess("crane")
    logged = defaultdict(list)
    out = wordle_metrics([won, unfinished], lambda k, v: logged[k].append(v), type=["repeated", "rare"])
    assert out == [None, None]
    means = {k: sum(v) / len(v) for k, v in logged.items()}
    assert means == {
        "wordle/win_rate": 0.5,
        "wordle/unfinished_rate": 0.5,
        "wordle/win_rate_repeated": 1.0,
        "wordle/win_rate_rare": 0.0,
        "wordle/guesses_when_won": 1.0,
    }, means
    print(f"metrics: {means}")


def main() -> None:
    args = arguments()
    if args.check:
        check()
        return

    from datasets import Dataset
    from peft import LoraConfig
    from trl import GRPOConfig, GRPOTrainer

    smoke, local = args.smoke, args.local
    model = args.model or ("Qwen/Qwen3.5-0.8B" if local else "Qwen/Qwen3.5-2B")
    if local:
        # No vLLM: transformers generates. Thinking off and short turns keep a step to minutes.
        generation = dict(
            use_vllm=False,
            generation_kwargs={"max_new_tokens": 512},
            chat_template_kwargs={"enable_thinking": args.thinking},
            model_init_kwargs={"dtype": "float32", "revision": MODEL_REVISIONS.get(model)},
            bf16=False,
        )
    else:
        # vLLM and the trainer share one GPU; vLLM sleeps (frees its memory) during each update.
        generation = dict(
            use_vllm=True,
            vllm_mode="colocate",
            vllm_gpu_memory_utilization=args.vllm_memory,
            vllm_max_model_length=MAX_COMPLETION_LENGTH + 2048,  # the game plus the ~750-token prompt
            vllm_enable_sleep_mode=True,
            generation_kwargs={"max_tokens": MAX_TOKENS_PER_TURN},
            chat_template_kwargs={"enable_thinking": args.thinking},
            model_init_kwargs={"dtype": "bfloat16", "revision": MODEL_REVISIONS.get(model)},
            bf16=True,
        )
    config = GRPOConfig(
        output_dir=args.output,
        max_steps=2 if smoke else args.steps,
        # One step = 4 words x 4 games. The batch must be a multiple of num_generations.
        num_generations=2 if smoke else 4,
        per_device_train_batch_size=2 if smoke else 4,
        gradient_accumulation_steps=1 if smoke else 4,
        learning_rate=1e-5,  # LoRA adapters take a higher rate than full fine-tuning
        beta=0.0,  # no KL penalty, as in the repo's other GRPO recipes
        loss_type="dapo",
        temperature=1.0,  # the temperature the rollout experiments used
        max_completion_length=4096 if local else MAX_COMPLETION_LENGTH,
        max_tool_calling_iterations=MAX_TOOL_CALLING_ITERATIONS,
        **generation,
        gradient_checkpointing=True,
        # Validation: the baseline before any training, then every eval_steps.
        eval_strategy="no" if smoke else "steps",
        eval_steps=args.eval_steps,
        eval_on_start=not smoke,
        num_generations_eval=4,
        per_device_eval_batch_size=4,
        # Every save is pushed to the private hub repo (hub_strategy "every_save"), so a crash at the
        # end of the job (seen in the smoke test, after training finished) cannot lose the adapter.
        save_steps=25,
        hub_strategy="every_save",
        logging_steps=1,
        log_completions=True,  # print a few games each step, to read them as we did in the rollouts
        report_to="trackio" if args.trackio_space else "none",
        trackio_space_id=args.trackio_space,  # private, like the hub repo (hub_private_repo)
        trackio_static_space_id=False,  # no extra dashboard Space after training
        project="wordle-grpo",
        push_to_hub=bool(args.hub_model_id),
        hub_model_id=args.hub_model_id,
        hub_private_repo=True,
        seed=0,
    )
    trainer = GRPOTrainer(
        model=model,
        args=config,
        train_dataset=Dataset.from_list(load_rows("train")),
        eval_dataset=None if smoke else Dataset.from_list(load_rows("val")),
        environment_factory=WordleEnv,  # its get_reward() is the training reward
        reward_funcs=[wordle_metrics],  # logging only, see wordle_metrics
        peft_config=LoraConfig(r=16, lora_alpha=32, target_modules="all-linear", task_type="CAUSAL_LM"),
    )
    trainer.train()
    trainer.save_model(str(Path(args.output) / "final"))
    if args.hub_model_id:
        trainer.push_to_hub()


if __name__ == "__main__":
    main()
