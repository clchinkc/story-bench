# The writing tool

The part of this repository that is in use: a 4B voice model that continues the owner's scenes in Traditional
Chinese, and the `write-continue` skill that puts it in the writing flow.

This file is the single source of truth for the artifact. Numbers elsewhere are history.

## Current artifact

| | |
|---|---|
| model | `voice-zh-v10-Q4_K_M.gguf` (2.6 GB) |
| location | `~/models/gguf/`, served on `http://127.0.0.1:8771` |
| started by | `scripts/write_continue_note.py` on demand — it probes, launches, and waits for health |
| base | `Qwen/Qwen3.5-4B`, LoRA r32, merged and quantised |

Three artifacts were trained in sequence. v1 and v9 are superseded and deleted; the frozen held-out set that
compared them is not.

## Corpus

`dataset/story_rl/voice.json` — 141 tasks from the six posted stories: **108 train / 33 held out**. The
held-out tasks are byte-identical to the ones every earlier round was scored on, so a result measured today
is comparable with one measured yesterday.

The corpus is pinned in `src/story_rl/prose.py`, the way `shape_a` and `corpus` pin theirs. It used to be two
environment variables so one builder could reach a second corpus; with one corpus in use that switch was a
footgun, and it silently trained two runs on the wrong text. The English corpus it could reach was unused and
is deleted.

`dataset/story_rl/archive/voice-v1.json` is the superseded 81-task corpus, kept because it is the provenance of
the shipped comparison.

The 33 held-out openings are the measuring instrument. Do not add tasks from a held-out story to the training
side; the builder will not stop you, and the split then measures nothing.

## Training

```
shape       prose (src/story_rl/prose.py) — the name is the task family, the corpus is the instance
recipe      GRPO, 68 steps = 5 epochs at batch 8 over 108 tasks
reward      judge craft score x length factor, gated by a lint veto and a character veto
judge       deepseek-chat via api.deepseek.com — never through OpenRouter (owner ruling, enforced in code)
```

Regenerate and run:

```
uv run python3 scripts/build_traditional_map.py --corpus <posted stories>
uv run python3 scripts/bench.py estimate --shape prose --steps 68
STORY_RL_APPROVED_USD=4.74 uv run python3 scripts/bench.py train --shape prose --steps 68
```

A training run takes about an hour and must be detached (`nohup … & disown`): the harness reaps jobs that
outlive their turn, which is how five earlier runs died at 6–15 steps with no traceback.

The test suite runs offline, so it reads the tokenizer from the HuggingFace cache. On a cold machine that cache
is empty and seven pipeline tests fail with a download error that looks like a network outage; warm it once
(`uv run python3 -c "from tinker_cookbook.tokenizer_utils import get_tokenizer; get_tokenizer('Qwen/Qwen3.5-4B')"`)
and they pass.

## Characters

The author writes Traditional Chinese. The model used to write simplified characters in **52 %** of its
generations, and the reward could not see it.

`src/story_rl/traditional.py` owns the rule. `traditional_map.json` is generated from her own prose
(`scripts/build_traditional_map.py`), so her usage is the authority and no character she writes can be
rewritten. One-to-many characters are word rules or untouched.

The negative control is the contract: `audit()` returns zero findings on her 59,563 characters and `rewrite()`
leaves that text byte-identical. **A repair that "corrects" her prose is worse than no repair**, because a
wrong-but-Traditional character reads as correct.

It is enforced twice — the reward vetoes a rollout carrying one, and the skill rewrites the draft and names
every correction in the callout.

## Measured, and what the numbers mean

Every number below was re-measured on 2026-12-08 through **`api.deepseek.com`** — the route D005 calls
authority. Nothing here is a local-judge reading.

| | |
|---|---|
| simplified characters in a generation | v1 52 % → v9 25 % → **v10 2 %** (0 of 12 on device) |
| **v10 vs v9, frozen 33** | **32 better / 0 worse / 1 unchanged, p = 4.7e-10** — v10 0.646, v9 0.293 |
| **v10 vs v9, formula-free v10 only** | **18 better / 1 unchanged / 0 worse, p = 7.6e-06** — v10 0.636, v9 0.293 |
| v10 formula-bearing vs formula-free, same model | 7 better / 10 worse / 0 unchanged, p = 0.63 |
| v9 vs v1, frozen 33, one pass | 19 better / 12 worse, p = 0.28 |
| the formula in v10 vs v9 vs the author | **v10 66/99 · v9 0/99 · author 0/141 continuations** |

**The 32-0-1 survives, and the fingerprint is not the reason it survives.** Three comparisons answer the
question the E1 substitution probe was built to ask:

1. v10 beats v9 on all 33 tasks, 32-0-1.
2. Restrict v10 to the **33 rollouts that carry no marker at all** — 19 tasks keep at least one — and it
   still wins **18-1-0**. The template is not in the text and the result does not move (0.646 → 0.636).
3. Inside v10, the 66 formula-bearing rollouts do **not** out-score the 33 formula-free ones: 7 tasks up,
   10 down, p = 0.63. If the judge were paying for the formula, this is where it would show, and it does
   not.

So the earlier reading — "the judge pays for the template, so the 32-0-1 is at least partly that payment" —
**was wrong, and it was wrong because the evidence was mine.** `scripts/e1_formula_probe.py` replaced each
formula phrase with a twin I wrote, and the judge preferred the formula by a mean of 25 points locally and
10 points on the authority route. But a hand-written twin tests the judge against *my* idea of the same
narrative job; it says nothing about the rollouts the model actually produced. The within-model comparison
is the one that tests the claim, and it finds no advantage.

**What the E1 number still means.** The formula is real and it is v10's own habit — 66 of 99 rollouts, 0 of
v9's, 0 of the author's 141. It marks the model as trained, which is why it breaks a blind read (a pair
whose arms differ in it is now refused). It is not, on this evidence, what the reward is buying.

**Absolute craft scores are a property of the judge route.** The same 99 generations scored 0.697 through
OpenRouter and 0.283 through `api.deepseek.com` with an identical request body. Only paired comparisons
inside one pass are portable; no score in this repository may be compared with one from another route.

## Open

- **The judge prefers v10 and its owner does not.** On the authority route v10 beats v9 32-0-1
  (`p = 4.7e-10`); on a blind read of ten pairs the owner preferred `w1` over v10 four times and v10
  never. These are different questions — prose against a fixed earlier checkpoint, versus two arms posed
  side by side — and both readings are correct about what they measured. They point opposite ways about
  whether v10 is the model to ship, and the human reading is the one that decides. Nothing in this
  document should be read as overruling it.
- **A human has now read two paired rounds. Neither establishes a preference; the second is the one whose
  design holds.** Round 1 (2026-11-15 sheet, `base` vs `trained`): base 5, trained 2, one tie, two
  "neither", `p=0.45` — but the seed put `base` on the A side in 6 of 10 pairs while the owner chose A in
  6 of the 7 decisive ones, so reading order and arm were confounded. Round 2 (2026-12-07,
  `blind-read-pairs-v10-w1-2026-12-07.md`, v10 vs the `w1` checkpoint, ten unused held-out openings,
  freshly sampled locally): **v10 0, w1 4, three ties, three "neither", `p=0.125`**. The assignment was
  stratified there (A carried each arm exactly 5 of 10), so position cannot explain it — and with position
  neutralised the lean *repeated, stronger*. Four decisive pairs prove nothing on their own; together the
  two rounds say the same thing twice.
- **The E1 substitution probe is demoted, and its number no longer supports a claim about the reward.**
  `scripts/e1_formula_probe.py` swaps each formula phrase for a twin the same agent wrote, and the judge
  prefers the formula by ~10 points on the authority route. But the twins test the judge against one
  agent's idea of the same narrative job, not against the model's own text. The within-model comparison
  (`v10_subsets.py --keep only` vs `--keep free`) is over v10's own rollouts, and it finds no advantage
  (7 up / 10 down, p = 0.63). The probe still prices a phrase with the sentence held constant, which is
  worth knowing; it does not say what the reward buys.
- **The blind is threatened by a recognisable v10 signature, not by position.** Eight of v10's ten round-2
  continuations share a formula (指節泛白 / 磨著 / 洗不掉的痕 / 停住又放開). A reader who notices it can tell
  the arms apart without judging prose, which turns a preference test into a recognition test. The
  builder refuses a pair whose two sides differ in that signature (`formula.py`, D012); the formula itself
  is still unfixed, so a *symmetric* pair of formula texts remains uninformative rather than misleading.
- **`w1` is named "W1 Final" and still does not behave like stage-B.** The GGUF header carries
  `general.name = "W1 Final"` (an earlier note here said it carried no name at all — that was wrong), and
  the file name and mtime (2026-11-01 14:42) match the W1 stage-B run recorded in
  `🧭-GROUND-TRUTH/2026-10-30-story-rl-end-to-end/outputs/dissolved/w1-stageb/RESULTS.md` (2026-11-01
  13:43–13:46). **But a behavioural probe does not reproduce that run's signature** — stage-B's trained
  policy names the attribute and collapses length, and this checkpoint does neither (39 words, prose-shaped,
  near-identical to the base model on the same English prompt). So it is either a different checkpoint or a
  stage-B artefact whose behaviour does not survive quantisation. **Round 2 compared v10 with a checkpoint
  whose metadata claims W1 Final and whose behaviour contradicts it**; the arms are named by file in the key
  for exactly that reason.
- **The true base is loadable, and an earlier note here said otherwise.** `Qwen3.5-4B-Q4_K_M.gguf` loads and
  serves; the failure recorded on 2026-12-07 came from starting two servers at once, not from the file.
  A base comparison is therefore possible without re-fetching anything.
- **The context axis is unmeasured.** The skill sends 600 characters; the model trained on openings averaging
  42. A 10-task probe found −0.014 and could not resolve an effect at that power. Not "no effect".
