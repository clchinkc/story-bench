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

| | |
|---|---|
| simplified characters in a generation | v1 52 % → v9 25 % → **v10 2 %** (0 of 12 on device) |
| v10 vs v9, frozen 33, one pass | 32 better / 0 worse / 1 unchanged, p ≈ 0 — **the judge's preference, see below** |
| v9 vs v1, frozen 33, one pass | 19 better / 12 worse, p = 0.28 |
| the formula in v10 vs v9 vs the author | v10 64/99 · v9 0/99 · author 0/141 continuations — see § Open |

**The 32-0-1 is downgraded to "the judge preferred v10", not "v10's prose is better".** v10 carries a
fingerprint (指節泛白 / 磨著 / 洗不掉的痕 / 停住又放開) in 65 of 99 rollouts; v9 carries it in none; the
author's own continuations carry it in none. `scripts/e1_formula_probe.py` measures what the judge pays for
it: replacing the formula phrase with a same-job concrete detail, eight texts judged twice in one pass,
**mean −21.6 points** (formula higher 6, plain higher 0, tied 2; length accounts for none of it, r = −0.12).
The judge pays for the template, and the 32-0-1 is at least partly that payment.

**Absolute craft scores are a property of the judge route, not of the prose.** The same 99 generations scored
0.697 through OpenRouter and 0.283 through `api.deepseek.com` with an identical request body. Only paired
comparisons inside one pass are portable; no score in this repository may be compared with one from another
route.

## Scripts

| script | what it is for |
|---|---|
| `write_continue_note.py` | the writing surface: continue a note, append a callout, keep or delete |
| `build_traditional_map.py` | regenerate the character table from the corpus |
| `build_blind_read.py` | build the unlabelled sheet and its key |
| `score_blind_read.py` | turn keep/drop marks into a two-sided exact test |
| `bench.py` | estimate, train, sample, evaluate |

## Open

- **A human has now read two paired rounds. Neither establishes a preference; the second is the one whose
  design holds.** Round 1 (2026-11-15 sheet, `base` vs `trained`): base 5, trained 2, one tie, two
  "neither", `p=0.45` — but the seed put `base` on the A side in 6 of 10 pairs while the owner chose A in
  6 of the 7 decisive ones, so reading order and arm were confounded. Round 2 (2026-12-07,
  `blind-read-pairs-v10-w1-2026-12-07.md`, v10 vs the `w1` checkpoint, ten unused held-out openings,
  freshly sampled locally): **v10 0, w1 4, three ties, three "neither", `p=0.125`**. The assignment was
  stratified there (A carried each arm exactly 5 of 10), so position cannot explain it — and with position
  neutralised the lean *repeated, stronger*. Four decisive pairs prove nothing on their own; together the
  two rounds say the same thing twice.
- **The blind is threatened by a recognisable v10 signature, not by position.** Eight of v10's ten round-2
  continuations share a formula (指節泛白 / 磨著 / 洗不掉的痕 / 停住又放開). A reader who notices it can tell
  the arms apart without judging prose, which turns a preference test into a recognition test. Fix the
  formula (decoding penalty, or a corpus that does not teach it) before trusting any further pair result.
- **`w1`'s identity is unproven, and round 2 must be read accordingly.** `qwen35-4b-w1-Q4_K_M.gguf` carries
  no metadata naming its run, and no file in this repository or the vault names it. Its file name and its
  mtime (2026-11-01 14:42) match the W1 stage-B run recorded in
  `🧭-GROUND-TRUTH/2026-10-30-story-rl-end-to-end/outputs/dissolved/w1-stageb/RESULTS.md` (2026-11-01
  13:43–13:46), **but a behavioural probe does not reproduce that run's signature** — stage-B's trained
  policy names the attribute and collapses length, and this checkpoint does neither (39 words, prose-shaped,
  near-identical to the base model on the same English prompt). So it is either a different checkpoint or a
  stage-B artefact whose behaviour does not survive quantisation. **Round 2 compared v10 with an
  unidentified checkpoint**; the arms are named by file in the key for exactly that reason.
- **The true base is loadable, and an earlier note here said otherwise.** `Qwen3.5-4B-Q4_K_M.gguf` loads and
  serves; the failure recorded on 2026-12-07 came from starting two servers at once, not from the file.
  A base comparison is therefore possible without re-fetching anything.
- **The context axis is unmeasured.** The skill sends 600 characters; the model trained on openings averaging
  42. A 10-task probe found −0.014 and could not resolve an effect at that power. Not "no effect".
