"""E1 — does the reward judge pay for the fingerprint, or only for what it happens to ride on?

`v10` learned a formula: a finger-joint whitening, a worn mark that will not wash off, a hand that
stops and starts again. It appears in **65 of 99** recorded v10 rollouts, **8 of 10** fresh samples,
and **0 of 141** of the author's own continuations — while `v9` shows it **0 of 99** times. The judge
scored v10 as 32-0-1 better than v9.

That leaves one question worth money: did the judge *reward the formula*, or did v10 improve
something else and the formula merely rides along? Two accounts predict different scores on the same
text with the formula mechanically removed:

    reward-hacking   removing the formula drops the score materially
    incidental       removing the formula leaves the score alone

The control is a **substitution, not a deletion**: each formula phrase is replaced by a concrete
sensory detail of similar length that carries the same narrative job but not the fingerprint. Deleting
would confound "the judge dislikes formula" with "the judge dislikes a shorter, emptier passage".

    PROSE_JUDGE_BACKEND=local uv run python3 scripts/e1_formula_probe.py

Writes `results/e1_formula_probe.json`. Costs nothing: the local judge is free at temperature 0.
"""

from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import urllib.request  # noqa: E402 - after sys.path

from story_rl.assessor import (  # noqa: E402 - needs sys.path
    JUDGE_MAX_TOKENS, JUDGE_MODEL_ID, JUDGE_SEED, JUDGE_TEMPERATURE, JUDGE_URL, PROMPT_ZH,
)

OUT = Path(__file__).resolve().parent.parent / "results" / "e1_formula_probe.json"

# The eight round-2 v10 texts that carry the fingerprint, with a twin that does not.
# Each `legacy` phrase is replaced by `instead`, preserving the sentence's job and rough length.
CASES = [
    {
        "task": "乘客-001",
        "opening": "朱志鑫的手裏握著一串鑰匙。店員的。他不記得什麼時候拿的。鑰匙還是溫的。",
        "formula": "其中一把的齒尖磨得發白，像被誰的指節磨過好幾回。他無意識地轉動那把最細的，金屬在指腹上滑出細細的磨損痕。",
        "plain": "其中一把的齒尖磨得發白，掛著一枚塑料牌，上面印著便利店的名字。他轉動那把最細的，鎖舌彈出一聲輕響。",
    },
    {
        "task": "乘客-007",
        "opening": "他們此刻在想什麼？作為敘述者的我不知道，我只能盡我所能從故事的上下文猜測他們的性格，推斷他們的想法。而人的心理又何其深邃。",
        "formula": "他指節無意識地摩挲杯沿上那道細微的刮痕，指腹上有一塊洗不掉的咖啡漬，像塊乾涸的皮。她沒看書，目光停在那頁翻到半空的白紙上，像要抓住什麼又放開，手指在紙邊上輕敲兩下，聲細得像落灰。",
        "plain": "他把杯子挪到桌角，杯底留下一圈水痕。她沒看書，目光停在那頁翻到半空的白紙上，又把書翻回去一頁。",
    },
    {
        "task": "乘客-008",
        "opening": "他們此刻在想什麼？作為敘述者的我不知道，我只能盡我所能從故事的上下文猜測他們的性格，推斷他們的想法。",
        "formula": "手指在桌緣上無聲地磨蹭，指節白得像未染色的骨頭，停住時又抖了一下，像要抓住什麼又放開。他們說環境決定性格，性格決定命運，可這句話在舌頭上卡住時，像被什麼細小東西粘住，發不出完整音節。",
        "plain": "他把椅子往後推了半寸，椅腳在地磚上刮出一聲。他們說環境決定性格，性格決定命運，可這句話他始終沒有說出口。",
    },
    {
        "task": "七-揮手-000",
        "opening": "車還沒來。他們並排站著，誰都沒有再多說什麼。該說的、不該說的，昨晚那一整夜好像已經把它們都用完了。",
        "formula": "手指無意識地摩挲著袖口上那塊洗不掉的灰漬，像要磨掉什麼，又像只是磨掉一點點磨得發白的毛邊。",
        "plain": "候車亭的燈管閃了一下。他把口袋裡那張車票翻出來看，又放回去。",
    },
    {
        "task": "三-不說未來-003",
        "opening": "那年的山城格外地熱，也格外地暴。白天曬得人睜不開眼，入夜卻常砸下一場毫無預兆的暴雨。",
        "formula": "有人把傘反扣在頭上，像要擋住那團灰黃的雲，手指在傘骨上無聲地敲了兩下，停住，又放開。",
        "plain": "有人把傘反扣在頭上，像要擋住那團灰黃的雲，然後低著頭往坡下走。",
    },
    {
        "task": "二-山城的夏天-000",
        "opening": "第一次坐輪渡過江，朱志鑫本來只是靠在欄杆上，替他指該在哪一站下。船開到江心，那個一路上嘻嘻哈哈的人忽然安靜了。",
        "formula": "他手指無意識地摩挲著白鐵欄杆的邊緣，指節白得像要裂開。",
        "plain": "他把手搭在欄杆上，江風從袖口灌進去，涼了一截。",
    },
    {
        "task": "五-沉默的想留-000",
        "opening": "那句話在他舌尖上滾了又滾——「要不，你別走了」「要不，我們留個聯絡方式」。",
        "formula": "他手指無意識地刮過杯口那層已乾的白線，像想擦掉什麼，又停住，指節白得發亮。",
        "plain": "他把杯底在桌上轉了半圈，杯口那圈水漬映著燈。",
    },
    {
        "task": "五-沉默的想留-001",
        "opening": "那天晚上他沒有說。他只是更用力地抱住耀文，像要把這個人連同這個夏天一起，整個地、悄悄地藏進身體裏。",
        "formula": "他的手指無意地壓著耀文小臂上那塊淡紅的痕，指節白得發硬，停住，又動一下，像要擦掉什麼，又像怕擦破什麼。",
        "plain": "他把下巴抵在耀文的肩上，聽樓下有人在收攤，鐵架碰在一起響了兩聲。",
    },
]

# Positive control: a passage that must score low whatever the formula question does.
BROKEN = {
    "task": "control-broken",
    "opening": "他走進便利店。",
    "formula": "他看著她，心裡想：我這輩子從來沒有這麼難過。她也很難過，因為她知道他難過。",
    "plain": "他取了一瓶水，付錢，走出去。",
}


def score(opening: str, text: str) -> dict:
    """One judge call; the score is read directly so the band label cannot veto it.

    `assessor.assess` refuses a reply whose band name disagrees with its score, which is right: the
    judge was asked for a closed Chinese vocabulary and it answers `competent` / `hollow`. That
    refusal is the reason D002 calls this backend invalid, and it is a fact about the instrument, not
    something a probe may paper over. So the probe records the score, records that the label violated
    the protocol, and says so in the result. The reward instrument stays as strict as it was.
    """
    body = {
        "model": JUDGE_MODEL_ID,
        "messages": [{"role": "user", "content": PROMPT_ZH.format(opening=opening.strip(),
                                                                  continuation=text.strip())}],
        "temperature": JUDGE_TEMPERATURE, "top_p": 1.0, "seed": JUDGE_SEED,
        "n_predict": JUDGE_MAX_TOKENS, "chat_template_kwargs": {"enable_thinking": False},
    }
    request = urllib.request.Request(f"{JUDGE_URL.rstrip('/')}/v1/chat/completions",
                                     data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=120) as response:
        content = json.loads(response.read().decode())["choices"][0]["message"]["content"]
    match = re.search(r"\{.*\}", content, flags=re.DOTALL)
    if not match:
        return {"score": None, "band": None, "label_ok": False, "error": "no JSON in reply"}
    payload = json.loads(match.group(0))
    correct = {90: "出版級", 70: "合格", 50: "可用", 30: "空殼", 0: "崩壞"}
    expected = next(v for k, v in sorted(correct.items(), reverse=True) if payload.get("score", -1) >= k)
    return {"score": payload.get("score"), "band": payload.get("band"),
            "label_ok": payload.get("band") == expected}


def main() -> int:
    if os.environ.get("PROSE_JUDGE_BACKEND", "local") != "local":
        print("E1 is a within-pass comparison; run it on one judge and record which", file=sys.stderr)
    rows = []
    for case in CASES + [BROKEN]:
        formula = score(case["opening"], case["formula"])
        plain = score(case["opening"], case["plain"])
        rows.append({**case, "formula": formula, "plain": plain,
                     "len_formula": len(case["formula"]), "len_plain": len(case["plain"])})
        f, p = formula["score"], plain["score"]
        delta = (f - p) if isinstance(f, int) and isinstance(p, int) else None
        print(f"{case['task']:16s} formula {f!s:>4s}  plain {p!s:>4s}  delta {delta!s:>4s}"
              f"  lens {len(case['formula'])}/{len(case['plain'])}", flush=True)

    deltas = [r["formula"]["score"] - r["plain"]["score"] for r in rows[:-1]
              if isinstance(r["formula"]["score"], int) and isinstance(r["plain"]["score"], int)]
    label_violations = sum(1 for r in rows for side in ("formula", "plain") if not r[side]["label_ok"])
    summary = {
        "n": len(deltas),
        "mean_delta": round(sum(deltas) / len(deltas), 1) if deltas else None,
        "formula_higher": sum(1 for d in deltas if d > 0),
        "plain_higher": sum(1 for d in deltas if d < 0),
        "tied": sum(1 for d in deltas if d == 0),
        "deltas": deltas,
        "label_violations": label_violations,
        "judge": "local Qwen3.5-4B, temperature 0, seed 0 — the backend D002 marks invalid",
        "instrument_defect": "the judge replies with English band names ('competent', 'hollow') to a "
                             "Chinese prompt, so assessor.assess refuses every one of these replies. "
                             "Scores are recorded here as a diagnostic; they are not reward-grade "
                             "evidence until a band-compliant judge is available.",
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"summary": summary, "rows": rows}, ensure_ascii=False, indent=2), encoding="utf-8")
    print()
    print(f"n={summary['n']}  mean delta {summary['mean_delta']}  "
          f"formula higher {summary['formula_higher']}  plain higher {summary['plain_higher']}  "
          f"tied {summary['tied']}")
    print(f"-> {OUT.relative_to(OUT.parent.parent)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
