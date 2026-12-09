

> **Historical methodology erratum.** 2026-09-21: original results/text below retain their original protocol and date. Legacy 50/50 scores, narrative templates and ensemble median do not establish objective literary quality or eliminate judge bias. Coverage, missing-field, context/oracle and cost defects limit comparisons. Reaggregate valid raw data, rejudge invalid grading, and regenerate affected episodes under a new version; no corrected experiment is claimed here. See [repair register](../docs/repair-register.md).

> **Leaderboard saturation disclosure.** 2026-12-07: the top five entries score >= 98.6% and the LLM-judge component is 100.0% for each of them, so the judge component no longer discriminates between the leading models.
>
> The composite 50/50 score therefore hides the saturation rather than showing it. Readers must not interpret the ranking as a literary-quality ordering. The repair plan is in the [repair register](../docs/repair-register.md).

# Story Theory Benchmark Leaderboard

*Last updated: 2026-03-06T21:55:41.874126*

## Overview

- **Models evaluated**: 42
- **Tasks**: 34
- **Evaluator models**: claude-haiku-4.5, gemini-2.5-flash, gpt-5-mini
- **Aggregation**: Median across evaluators
- **Scoring**: Programmatic (50%) + LLM Judge (50%)
- **Total generations**: 869
- **Total evaluations**: 2586
- **Total cost**: $43.1769

## Model Rankings

| Rank | Model | Company | Score | Gen Cost | Value | LLM Judge |
|------|-------|---------|-------|----------|---------|-----------|
| 1 | glm-5 | Z-Ai | 99.6% | $0.0033 | 30193.8 | 100.0% |
| 2 | gpt-5.4 | OpenAI | 99.6% | $0.0128 | 7781.0 | 100.0% |
| 3 | mercury-2 | Inception | 99.1% | $0.0006 | 176698.6 | 100.0% |
| 4 | qwen3.5-27b | Alibaba | 98.9% | $0.0115 | 8517.5 | 100.0% |
| 5 | qwen3.5-flash-02-23 | Alibaba | 98.6% | $0.0015 | 66735.0 | 100.0% |
| 6 | gemini-3.1-flash-lite-preview | Google | 98.4% | $0.0050 | 19549.9 | 100.0% |
| 7 | claude-opus-4.6 | Anthropic | 98.1% | $0.0226 | 4248.1 | 100.0% |
| 8 | gemini-3.1-flash-image-preview | Google | 97.4% | $0.0057 | 16549.6 | 100.0% |
| 9 | deepseek-v3.2 | DeepSeek | 92.2% | $0.1978 | 430.2 | 95.2% |
| 10 | claude-opus-4.5 | Anthropic | 90.9% | $2.8457 | 29.0 | 93.9% |
| 11 | step-3.5-flash | Stepfun | 90.1% | $0.0004 | 184280.7 | 100.0% |
| 12 | claude-sonnet-4.5 | Anthropic | 90.1% | $1.7390 | 46.6 | 93.6% |
| 13 | claude-sonnet-4 | Anthropic | 89.6% | $1.5932 | 50.4 | 93.3% |
| 14 | o3 | OpenAI | 89.5% | $0.9582 | 83.6 | 93.4% |
| 15 | glm-4.7 | Z-Ai | 88.8% | $0.6058 | 130.3 | 90.6% |
| 16 | kimi-k2-thinking | Moonshotai | 88.7% | $0.5782 | 136.1 | 92.4% |
| 17 | gemini-3-flash-preview | Google | 88.3% | $0.5896 | 132.4 | 91.2% |
| 18 | minimax-m2.1 | MiniMax | 86.9% | $0.3793 | 199.3 | 91.3% |
| 19 | claude-haiku-4.5 | Anthropic | 86.9% | $0.6956 | 108.5 | 90.0% |
| 20 | o3-mini | OpenAI | 86.9% | $0.5620 | 134.3 | 87.0% |
| 21 | deepseek-r1 | DeepSeek | 86.7% | $0.4157 | 180.9 | 93.1% |
| 22 | gemini-2.5-flash | Google | 85.7% | $0.4177 | 175.8 | 89.9% |
| 23 | gpt-4o | OpenAI | 85.6% | $0.8069 | 90.9 | 88.4% |
| 24 | grok-4 | xAI | 85.5% | $1.8858 | 38.7 | 93.1% |
| 25 | gemini-3-pro-preview | Google | 85.3% | $2.1086 | 34.5 | 91.8% |
| 26 | minimax-m2.5 | MiniMax | 85.2% | $0.0021 | 34862.9 | 100.0% |
| 27 | qwen3-235b-a22b | Alibaba | 84.5% | $0.2177 | 327.9 | 91.8% |
| 28 | mistral-small-creative | Mistral | 84.3% | $0.2119 | 335.2 | 88.4% |
| 29 | gpt-5 | OpenAI | 82.0% | $1.6176 | 41.6 | 93.7% |
| 30 | gpt-4o-mini | OpenAI | 81.7% | $0.1829 | 364.7 | 82.1% |
| 31 | gpt-5.2 | OpenAI | 80.3% | $1.7564 | 36.7 | 92.4% |
| 32 | gpt-5.1 | OpenAI | 78.5% | $1.5230 | 40.5 | 94.7% |
| 33 | minimax-m2 | MiniMax | 77.1% | $0.3116 | 190.7 | 89.1% |
| 34 | ministral-14b-2512 | Mistral | 77.1% | $0.1906 | 311.6 | 86.8% |
| 35 | llama-4-maverick | Meta | 72.2% | $0.1938 | 268.8 | 71.0% |

## Best Value (Score²/Cost)

*Higher = better value. Formula: Score² / Cost (rewards quality quadratically)*

| Rank | Model | Company | Score | Gen Cost | Value |
|------|-------|---------|-------|----------|-------|
| 1 | step-3.5-flash | Stepfun | 90.1% | $0.0004 | 184280.7 |
| 2 | mercury-2 | Inception | 99.1% | $0.0006 | 176698.6 |
| 3 | qwen3.5-flash-02-23 | Alibaba | 98.6% | $0.0015 | 66735.0 |
| 4 | minimax-m2.5 | MiniMax | 85.2% | $0.0021 | 34862.9 |
| 5 | glm-5 | Z-Ai | 99.6% | $0.0033 | 30193.8 |
| 6 | gemini-3.1-flash-lite-preview | Google | 98.4% | $0.0050 | 19549.9 |
| 7 | gemini-3.1-flash-image-preview | Google | 97.4% | $0.0057 | 16549.6 |
| 8 | qwen3.5-27b | Alibaba | 98.9% | $0.0115 | 8517.5 |
| 9 | gpt-5.4 | OpenAI | 99.6% | $0.0128 | 7781.0 |
| 10 | claude-opus-4.6 | Anthropic | 98.1% | $0.0226 | 4248.1 |
| 11 | deepseek-v3.2 | DeepSeek | 92.2% | $0.1978 | 430.2 |
| 12 | gpt-4o-mini | OpenAI | 81.7% | $0.1829 | 364.7 |
| 13 | mistral-small-creative | Mistral | 84.3% | $0.2119 | 335.2 |
| 14 | qwen3-235b-a22b | Alibaba | 84.5% | $0.2177 | 327.9 |
| 15 | ministral-14b-2512 | Mistral | 77.1% | $0.1906 | 311.6 |
| 16 | llama-4-maverick | Meta | 72.2% | $0.1938 | 268.8 |
| 17 | minimax-m2.1 | MiniMax | 86.9% | $0.3793 | 199.3 |
| 18 | minimax-m2 | MiniMax | 77.1% | $0.3116 | 190.7 |
| 19 | deepseek-r1 | DeepSeek | 86.7% | $0.4157 | 180.9 |
| 20 | gemini-2.5-flash | Google | 85.7% | $0.4177 | 175.8 |
| 21 | kimi-k2-thinking | Moonshotai | 88.7% | $0.5782 | 136.1 |
| 22 | o3-mini | OpenAI | 86.9% | $0.5620 | 134.3 |
| 23 | gemini-3-flash-preview | Google | 88.3% | $0.5896 | 132.4 |
| 24 | glm-4.7 | Z-Ai | 88.8% | $0.6058 | 130.3 |
| 25 | claude-haiku-4.5 | Anthropic | 86.9% | $0.6956 | 108.5 |
| 26 | gpt-4o | OpenAI | 85.6% | $0.8069 | 90.9 |
| 27 | o3 | OpenAI | 89.5% | $0.9582 | 83.6 |
| 28 | claude-sonnet-4 | Anthropic | 89.6% | $1.5932 | 50.4 |
| 29 | claude-sonnet-4.5 | Anthropic | 90.1% | $1.7390 | 46.6 |
| 30 | gpt-5 | OpenAI | 82.0% | $1.6176 | 41.6 |
| 31 | gpt-5.1 | OpenAI | 78.5% | $1.5230 | 40.5 |
| 32 | grok-4 | xAI | 85.5% | $1.8858 | 38.7 |
| 33 | gpt-5.2 | OpenAI | 80.3% | $1.7564 | 36.7 |
| 34 | gemini-3-pro-preview | Google | 85.3% | $2.1086 | 34.5 |
| 35 | claude-opus-4.5 | Anthropic | 90.9% | $2.8457 | 29.0 |

## Scores by Task Type

| Model | agentic_constraint_discovery | agentic_iterative_revision | agentic_planning_execution | beat_interpolation | beat_revision | constrained_continuation | critique_improvement | multi_beat_synthesis | theory_conversion |
|-------|-------|-------|-------|-------|-------|-------|-------|-------|-------|
| glm-5 | - | - | - | 99.6% | - | - | - | - | - |
| gpt-5.4 | - | - | - | 99.6% | - | - | - | - | - |
| mercury-2 | - | - | - | 99.1% | - | - | - | - | - |
| qwen3.5-27b | - | - | - | 98.9% | - | - | - | - | - |
| qwen3.5-flash-02-23 | - | - | - | 98.6% | - | - | - | - | - |
| gemini-3.1-flash-lite-preview | - | - | - | 98.4% | - | - | - | - | - |
| claude-opus-4.6 | - | - | - | 98.1% | - | - | - | - | - |
| gemini-3.1-flash-image-preview | - | - | - | 97.4% | - | - | - | - | - |
| deepseek-v3.2 | 72.8% | 89.5% | 96.1% | 98.4% | 96.0% | 95.5% | 87.9% | 90.9% | 95.8% |
| claude-opus-4.5 | 72.1% | 88.1% | 88.9% | 99.1% | 94.7% | 94.7% | 86.7% | 90.7% | 93.8% |
| step-3.5-flash | - | - | - | 90.1% | - | - | - | - | - |
| claude-sonnet-4.5 | 69.0% | 89.7% | 86.9% | 98.1% | 94.9% | 95.2% | 88.0% | 84.7% | 93.4% |
| claude-sonnet-4 | 69.6% | 90.8% | 87.8% | 98.2% | 94.0% | 93.4% | 87.0% | 83.1% | 92.3% |
| o3 | 59.3% | 93.9% | 91.6% | 99.1% | 95.2% | 87.9% | 88.1% | 92.9% | 88.6% |
| glm-4.7 | 62.3% | 88.2% | 92.8% | 97.5% | 87.9% | 94.9% | 86.3% | 90.1% | 92.0% |
| kimi-k2-thinking | 73.1% | 91.4% | 94.7% | 91.9% | 95.3% | 93.2% | 80.9% | 90.3% | 83.7% |
| gemini-3-flash-preview | 62.2% | 90.4% | 94.4% | 97.4% | 86.9% | 91.6% | 86.3% | 89.8% | 90.2% |
| minimax-m2.1 | 55.1% | 91.5% | 90.8% | 92.6% | 94.5% | 89.1% | 86.4% | 77.9% | 93.1% |
| claude-haiku-4.5 | 62.0% | 85.9% | 90.8% | 98.0% | 86.7% | 94.2% | 86.3% | 74.0% | 92.6% |
| o3-mini | 64.6% | 85.5% | 79.4% | 99.2% | 84.2% | 95.8% | 83.1% | 88.8% | 91.7% |
| deepseek-r1 | 63.9% | 92.2% | 92.5% | 93.1% | 95.0% | 79.2% | 88.2% | 73.0% | 93.5% |
| gemini-2.5-flash | 62.1% | 85.2% | 71.2% | 98.3% | 95.8% | 84.9% | 80.4% | 88.3% | 90.4% |
| gpt-4o | 54.0% | 82.8% | 80.9% | 96.7% | 92.5% | 93.8% | 75.4% | 88.8% | 92.4% |
| grok-4 | 64.4% | 88.0% | 96.4% | 82.6% | 93.9% | 82.8% | 85.5% | 84.4% | 87.7% |
| gemini-3-pro-preview | 43.0% | 93.1% | 94.4% | 97.6% | 87.2% | 83.2% | 90.7% | 78.0% | 88.6% |
| minimax-m2.5 | - | - | - | 85.2% | - | - | - | - | - |
| qwen3-235b-a22b | 38.7% | 90.9% | 90.1% | 96.2% | 94.5% | 81.3% | 88.0% | 74.6% | 89.7% |
| mistral-small-creative | 62.3% | 88.4% | 87.0% | 91.7% | 85.0% | 83.8% | 85.1% | 76.2% | 91.1% |
| gpt-5 | 54.2% | 92.8% | 93.9% | 93.3% | 95.8% | 75.0% | 87.3% | 68.8% | 66.1% |
| gpt-4o-mini | 52.9% | 71.0% | 81.2% | 94.8% | 80.6% | 93.2% | 71.2% | 86.7% | 91.7% |
| gpt-5.2 | 81.4% | 92.2% | 91.5% | 82.7% | 86.4% | 67.4% | 88.8% | 66.1% | 66.4% |
| gpt-5.1 | 65.0% | 90.9% | 92.7% | 74.4% | 92.7% | 67.3% | 88.3% | 67.0% | 66.2% |
| minimax-m2 | 26.0% | 90.2% | 93.0% | 72.8% | 92.9% | 84.2% | 86.4% | 60.0% | 75.6% |
| ministral-14b-2512 | 68.0% | 84.2% | 81.6% | 79.2% | 78.6% | 65.9% | 87.2% | 67.5% | 78.9% |
| llama-4-maverick | 46.7% | 39.6% | 81.3% | 93.2% | 72.6% | 84.9% | 60.0% | 74.5% | 79.9% |

## Component Breakdown by Task Type


### glm-5

| Task Type | Score | Programmatic | LLM Judge |
|-----------|-------|--------------|-----------|
| beat_interpolation | 99.6% | 99.3% | 100.0% |

### gpt-5.4

| Task Type | Score | Programmatic | LLM Judge |
|-----------|-------|--------------|-----------|
| beat_interpolation | 99.6% | 99.3% | 100.0% |

### mercury-2

| Task Type | Score | Programmatic | LLM Judge |
|-----------|-------|--------------|-----------|
| beat_interpolation | 99.1% | 98.2% | 100.0% |

### qwen3.5-27b

| Task Type | Score | Programmatic | LLM Judge |
|-----------|-------|--------------|-----------|
| beat_interpolation | 98.9% | 97.8% | 100.0% |

### qwen3.5-flash-02-23

| Task Type | Score | Programmatic | LLM Judge |
|-----------|-------|--------------|-----------|
| beat_interpolation | 98.6% | 97.2% | 100.0% |

### gemini-3.1-flash-lite-preview

| Task Type | Score | Programmatic | LLM Judge |
|-----------|-------|--------------|-----------|
| beat_interpolation | 98.4% | 96.9% | 100.0% |

### claude-opus-4.6

| Task Type | Score | Programmatic | LLM Judge |
|-----------|-------|--------------|-----------|
| beat_interpolation | 98.1% | 96.1% | 100.0% |

### gemini-3.1-flash-image-preview

| Task Type | Score | Programmatic | LLM Judge |
|-----------|-------|--------------|-----------|
| beat_interpolation | 97.4% | 94.7% | 100.0% |

### deepseek-v3.2

| Task Type | Score | Programmatic | LLM Judge |
|-----------|-------|--------------|-----------|
| agentic_constraint_discovery | 72.8% | - | 76.7% |
| agentic_iterative_revision | 89.5% | - | 89.7% |
| agentic_planning_execution | 96.1% | - | 96.7% |
| beat_interpolation | 98.4% | 94.0% | 100.0% |
| beat_revision | 96.0% | 97.9% | 96.8% |
| constrained_continuation | 95.5% | 89.4% | 100.0% |
| critique_improvement | 87.9% | - | 92.8% |
| multi_beat_synthesis | 90.9% | 69.9% | 99.1% |
| theory_conversion | 95.8% | 86.1% | 98.7% |

### claude-opus-4.5

| Task Type | Score | Programmatic | LLM Judge |
|-----------|-------|--------------|-----------|
| agentic_constraint_discovery | 72.1% | - | 80.6% |
| agentic_iterative_revision | 88.1% | - | 90.0% |
| agentic_planning_execution | 88.9% | - | 88.9% |
| beat_interpolation | 99.1% | 96.5% | 100.0% |
| beat_revision | 94.7% | 94.0% | 94.8% |
| constrained_continuation | 94.7% | 78.7% | 100.0% |
| critique_improvement | 86.7% | - | 89.2% |
| multi_beat_synthesis | 90.7% | 73.2% | 95.5% |
| theory_conversion | 93.8% | 77.3% | 98.9% |

### step-3.5-flash

| Task Type | Score | Programmatic | LLM Judge |
|-----------|-------|--------------|-----------|
| beat_interpolation | 90.1% | 80.2% | 100.0% |

### claude-sonnet-4.5

| Task Type | Score | Programmatic | LLM Judge |
|-----------|-------|--------------|-----------|
| agentic_constraint_discovery | 69.0% | - | 73.9% |
| agentic_iterative_revision | 89.7% | - | 90.0% |
| agentic_planning_execution | 86.9% | - | 86.9% |
| beat_interpolation | 98.1% | 92.3% | 100.0% |
| beat_revision | 94.9% | 93.5% | 95.9% |
| constrained_continuation | 95.2% | 80.6% | 100.0% |
| critique_improvement | 88.0% | - | 89.1% |
| multi_beat_synthesis | 84.7% | 69.9% | 99.1% |
| theory_conversion | 93.4% | 75.4% | 99.2% |

### claude-sonnet-4

| Task Type | Score | Programmatic | LLM Judge |
|-----------|-------|--------------|-----------|
| agentic_constraint_discovery | 69.6% | - | 72.2% |
| agentic_iterative_revision | 90.8% | - | 91.1% |
| agentic_planning_execution | 87.8% | - | 90.0% |
| beat_interpolation | 98.2% | 93.2% | 99.9% |
| beat_revision | 94.0% | 93.9% | 94.8% |
| constrained_continuation | 93.4% | 77.4% | 98.0% |
| critique_improvement | 87.0% | - | 90.9% |
| multi_beat_synthesis | 83.1% | 69.6% | 96.1% |
| theory_conversion | 92.3% | 72.8% | 98.4% |

### o3

| Task Type | Score | Programmatic | LLM Judge |
|-----------|-------|--------------|-----------|
| agentic_constraint_discovery | 59.3% | - | 62.2% |
| agentic_iterative_revision | 93.9% | - | 94.6% |
| agentic_planning_execution | 91.6% | - | 90.9% |
| beat_interpolation | 99.1% | 96.6% | 100.0% |
| beat_revision | 95.2% | 93.4% | 95.8% |
| constrained_continuation | 87.9% | 79.5% | 100.0% |
| critique_improvement | 88.1% | - | 91.2% |
| multi_beat_synthesis | 92.9% | 72.0% | 99.8% |
| theory_conversion | 88.6% | 79.8% | 97.7% |

### glm-4.7

| Task Type | Score | Programmatic | LLM Judge |
|-----------|-------|--------------|-----------|
| agentic_constraint_discovery | 62.3% | - | 68.3% |
| agentic_iterative_revision | 88.2% | - | 88.1% |
| agentic_planning_execution | 92.8% | - | 93.0% |
| beat_interpolation | 97.5% | 95.0% | 100.0% |
| beat_revision | 87.9% | 97.4% | 78.4% |
| constrained_continuation | 94.9% | 89.9% | 100.0% |
| critique_improvement | 86.3% | - | 87.9% |
| multi_beat_synthesis | 90.1% | 82.5% | 97.7% |
| theory_conversion | 92.0% | 85.6% | 98.4% |

### kimi-k2-thinking

| Task Type | Score | Programmatic | LLM Judge |
|-----------|-------|--------------|-----------|
| agentic_constraint_discovery | 73.1% | - | 76.1% |
| agentic_iterative_revision | 91.4% | - | 91.9% |
| agentic_planning_execution | 94.7% | - | 95.2% |
| beat_interpolation | 91.9% | 84.2% | 99.6% |
| beat_revision | 95.3% | 94.8% | 95.9% |
| constrained_continuation | 93.2% | 87.0% | 99.3% |
| critique_improvement | 80.9% | - | 84.2% |
| multi_beat_synthesis | 90.3% | 82.5% | 98.1% |
| theory_conversion | 83.7% | 81.2% | 86.2% |

### gemini-3-flash-preview

| Task Type | Score | Programmatic | LLM Judge |
|-----------|-------|--------------|-----------|
| agentic_constraint_discovery | 62.2% | - | 71.1% |
| agentic_iterative_revision | 90.4% | - | 90.3% |
| agentic_planning_execution | 94.4% | - | 95.6% |
| beat_interpolation | 97.4% | 95.5% | 99.2% |
| beat_revision | 86.9% | 95.5% | 78.2% |
| constrained_continuation | 91.6% | 83.1% | 100.0% |
| critique_improvement | 86.3% | - | 88.6% |
| multi_beat_synthesis | 89.8% | 82.0% | 97.6% |
| theory_conversion | 90.2% | 81.5% | 98.9% |

### minimax-m2.1

| Task Type | Score | Programmatic | LLM Judge |
|-----------|-------|--------------|-----------|
| agentic_constraint_discovery | 55.1% | - | 56.7% |
| agentic_iterative_revision | 91.5% | - | 92.2% |
| agentic_planning_execution | 90.8% | - | 89.8% |
| beat_interpolation | 92.6% | 85.2% | 100.0% |
| beat_revision | 94.5% | 94.1% | 94.8% |
| constrained_continuation | 89.1% | 78.8% | 99.3% |
| critique_improvement | 86.4% | - | 88.0% |
| multi_beat_synthesis | 77.9% | 64.5% | 91.4% |
| theory_conversion | 93.1% | 88.3% | 97.9% |

### claude-haiku-4.5

| Task Type | Score | Programmatic | LLM Judge |
|-----------|-------|--------------|-----------|
| agentic_constraint_discovery | 62.0% | - | 71.1% |
| agentic_iterative_revision | 85.9% | - | 87.0% |
| agentic_planning_execution | 90.8% | - | 90.3% |
| beat_interpolation | 98.0% | 91.8% | 100.0% |
| beat_revision | 86.7% | 91.8% | 77.5% |
| constrained_continuation | 94.2% | 77.8% | 99.6% |
| critique_improvement | 86.3% | - | 89.4% |
| multi_beat_synthesis | 74.0% | 73.0% | 91.8% |
| theory_conversion | 92.6% | 74.0% | 98.6% |

### o3-mini

| Task Type | Score | Programmatic | LLM Judge |
|-----------|-------|--------------|-----------|
| agentic_constraint_discovery | 64.6% | - | 66.1% |
| agentic_iterative_revision | 85.5% | - | 84.2% |
| agentic_planning_execution | 79.4% | - | 82.8% |
| beat_interpolation | 99.2% | 97.2% | 99.8% |
| beat_revision | 84.2% | 94.5% | 71.7% |
| constrained_continuation | 95.8% | 84.1% | 99.6% |
| critique_improvement | 83.1% | - | 84.2% |
| multi_beat_synthesis | 88.8% | 72.7% | 92.1% |
| theory_conversion | 91.7% | 72.5% | 97.2% |

### deepseek-r1

| Task Type | Score | Programmatic | LLM Judge |
|-----------|-------|--------------|-----------|
| agentic_constraint_discovery | 63.9% | - | 66.7% |
| agentic_iterative_revision | 92.2% | - | 92.2% |
| agentic_planning_execution | 92.5% | - | 92.2% |
| beat_interpolation | 93.1% | 94.1% | 100.0% |
| beat_revision | 95.0% | 96.9% | 95.8% |
| constrained_continuation | 79.2% | 89.6% | 99.2% |
| critique_improvement | 88.2% | - | 90.2% |
| multi_beat_synthesis | 73.0% | 69.5% | 93.4% |
| theory_conversion | 93.5% | 75.8% | 99.1% |

### gemini-2.5-flash

| Task Type | Score | Programmatic | LLM Judge |
|-----------|-------|--------------|-----------|
| agentic_constraint_discovery | 62.1% | - | 65.6% |
| agentic_iterative_revision | 85.2% | - | 86.1% |
| agentic_planning_execution | 71.2% | - | 68.6% |
| beat_interpolation | 98.3% | 93.0% | 100.0% |
| beat_revision | 95.8% | 97.0% | 95.0% |
| constrained_continuation | 84.9% | 77.6% | 99.6% |
| critique_improvement | 80.4% | - | 85.6% |
| multi_beat_synthesis | 88.3% | 69.3% | 97.6% |
| theory_conversion | 90.4% | 77.0% | 96.9% |

### gpt-4o

| Task Type | Score | Programmatic | LLM Judge |
|-----------|-------|--------------|-----------|
| agentic_constraint_discovery | 54.0% | - | 56.7% |
| agentic_iterative_revision | 82.8% | - | 81.7% |
| agentic_planning_execution | 80.9% | - | 83.3% |
| beat_interpolation | 96.7% | 87.2% | 99.8% |
| beat_revision | 92.5% | 95.2% | 90.6% |
| constrained_continuation | 93.8% | 75.1% | 100.0% |
| critique_improvement | 75.4% | - | 77.8% |
| multi_beat_synthesis | 88.8% | 68.0% | 93.6% |
| theory_conversion | 92.4% | 71.7% | 98.9% |

### grok-4

| Task Type | Score | Programmatic | LLM Judge |
|-----------|-------|--------------|-----------|
| agentic_constraint_discovery | 64.4% | - | 66.7% |
| agentic_iterative_revision | 88.0% | - | 87.4% |
| agentic_planning_execution | 96.4% | - | 95.3% |
| beat_interpolation | 82.6% | 91.0% | 99.7% |
| beat_revision | 93.9% | 90.8% | 94.6% |
| constrained_continuation | 82.8% | 78.7% | 99.6% |
| critique_improvement | 85.5% | - | 89.0% |
| multi_beat_synthesis | 84.4% | 69.7% | 98.9% |
| theory_conversion | 87.7% | 71.2% | 98.2% |

### gemini-3-pro-preview

| Task Type | Score | Programmatic | LLM Judge |
|-----------|-------|--------------|-----------|
| agentic_constraint_discovery | 43.0% | - | 71.7% |
| agentic_iterative_revision | 93.1% | - | 93.3% |
| agentic_planning_execution | 94.4% | - | 95.2% |
| beat_interpolation | 97.6% | 94.5% | 100.0% |
| beat_revision | 87.2% | 92.5% | 78.2% |
| constrained_continuation | 83.2% | 74.6% | 99.6% |
| critique_improvement | 90.7% | - | 92.6% |
| multi_beat_synthesis | 78.0% | 73.9% | 96.7% |
| theory_conversion | 88.6% | 71.1% | 97.7% |

### minimax-m2.5

| Task Type | Score | Programmatic | LLM Judge |
|-----------|-------|--------------|-----------|
| beat_interpolation | 85.2% | 70.3% | 100.0% |

### qwen3-235b-a22b

| Task Type | Score | Programmatic | LLM Judge |
|-----------|-------|--------------|-----------|
| agentic_constraint_discovery | 38.7% | - | 64.4% |
| agentic_iterative_revision | 90.9% | - | 91.1% |
| agentic_planning_execution | 90.1% | - | 90.1% |
| beat_interpolation | 96.2% | 92.7% | 99.7% |
| beat_revision | 94.5% | 92.9% | 94.9% |
| constrained_continuation | 81.3% | 74.7% | 99.8% |
| critique_improvement | 88.0% | - | 89.8% |
| multi_beat_synthesis | 74.6% | 74.4% | 88.9% |
| theory_conversion | 89.7% | 85.1% | 96.8% |

### mistral-small-creative

| Task Type | Score | Programmatic | LLM Judge |
|-----------|-------|--------------|-----------|
| agentic_constraint_discovery | 62.3% | - | 68.3% |
| agentic_iterative_revision | 88.4% | - | 88.9% |
| agentic_planning_execution | 87.0% | - | 85.4% |
| beat_interpolation | 91.7% | 83.3% | 100.0% |
| beat_revision | 85.0% | 93.8% | 76.1% |
| constrained_continuation | 83.8% | 69.6% | 98.1% |
| critique_improvement | 85.1% | - | 88.2% |
| multi_beat_synthesis | 76.2% | 64.6% | 87.8% |
| theory_conversion | 91.1% | 85.3% | 97.0% |

### gpt-5

| Task Type | Score | Programmatic | LLM Judge |
|-----------|-------|--------------|-----------|
| agentic_constraint_discovery | 54.2% | - | 62.8% |
| agentic_iterative_revision | 92.8% | - | 93.9% |
| agentic_planning_execution | 93.9% | - | 96.7% |
| beat_interpolation | 93.3% | 87.2% | 100.0% |
| beat_revision | 95.8% | 94.2% | 96.2% |
| constrained_continuation | 75.0% | 59.0% | 99.6% |
| critique_improvement | 87.3% | - | 90.2% |
| multi_beat_synthesis | 68.8% | 62.3% | 98.7% |
| theory_conversion | 66.1% | 70.0% | 97.1% |

### gpt-4o-mini

| Task Type | Score | Programmatic | LLM Judge |
|-----------|-------|--------------|-----------|
| agentic_constraint_discovery | 52.9% | - | 57.2% |
| agentic_iterative_revision | 71.0% | - | 70.0% |
| agentic_planning_execution | 81.2% | - | 81.7% |
| beat_interpolation | 94.8% | 91.8% | 99.5% |
| beat_revision | 80.6% | 92.6% | 64.9% |
| constrained_continuation | 93.2% | 75.4% | 98.7% |
| critique_improvement | 71.2% | - | 74.2% |
| multi_beat_synthesis | 86.7% | 69.6% | 88.5% |
| theory_conversion | 91.7% | 74.1% | 96.4% |

### gpt-5.2

| Task Type | Score | Programmatic | LLM Judge |
|-----------|-------|--------------|-----------|
| agentic_constraint_discovery | 81.4% | - | 86.7% |
| agentic_iterative_revision | 92.2% | - | 92.2% |
| agentic_planning_execution | 91.5% | - | 90.7% |
| beat_interpolation | 82.7% | 85.0% | 100.0% |
| beat_revision | 86.4% | 90.6% | 77.9% |
| constrained_continuation | 67.4% | 69.9% | 99.8% |
| critique_improvement | 88.8% | - | 90.4% |
| multi_beat_synthesis | 66.1% | 70.0% | 97.2% |
| theory_conversion | 66.4% | 70.0% | 97.9% |

### gpt-5.1

| Task Type | Score | Programmatic | LLM Judge |
|-----------|-------|--------------|-----------|
| agentic_constraint_discovery | 65.0% | - | 78.9% |
| agentic_iterative_revision | 90.9% | - | 90.6% |
| agentic_planning_execution | 92.7% | - | 93.9% |
| beat_interpolation | 74.4% | 81.3% | 100.0% |
| beat_revision | 92.7% | 93.0% | 95.9% |
| constrained_continuation | 67.3% | 70.0% | 99.6% |
| critique_improvement | 88.3% | - | 90.9% |
| multi_beat_synthesis | 67.0% | 70.0% | 99.1% |
| theory_conversion | 66.2% | 69.9% | 97.4% |

### minimax-m2

| Task Type | Score | Programmatic | LLM Judge |
|-----------|-------|--------------|-----------|
| agentic_constraint_discovery | 26.0% | - | 43.3% |
| agentic_iterative_revision | 90.2% | - | 90.8% |
| agentic_planning_execution | 93.0% | - | 94.4% |
| beat_interpolation | 72.8% | 78.0% | 97.7% |
| beat_revision | 92.9% | 92.2% | 91.6% |
| constrained_continuation | 84.2% | 70.8% | 98.8% |
| critique_improvement | 86.4% | - | 89.2% |
| multi_beat_synthesis | 60.0% | 70.0% | 84.9% |
| theory_conversion | 75.6% | 71.0% | 98.0% |

### ministral-14b-2512

| Task Type | Score | Programmatic | LLM Judge |
|-----------|-------|--------------|-----------|
| agentic_constraint_discovery | 68.0% | - | 69.4% |
| agentic_iterative_revision | 84.2% | - | 82.4% |
| agentic_planning_execution | 81.6% | - | 79.5% |
| beat_interpolation | 79.2% | 78.4% | 99.2% |
| beat_revision | 78.6% | 83.2% | 73.7% |
| constrained_continuation | 65.9% | 69.9% | 96.9% |
| critique_improvement | 87.2% | - | 87.7% |
| multi_beat_synthesis | 67.5% | 69.8% | 88.2% |
| theory_conversion | 78.9% | 70.0% | 97.6% |

### llama-4-maverick

| Task Type | Score | Programmatic | LLM Judge |
|-----------|-------|--------------|-----------|
| agentic_constraint_discovery | 46.7% | - | 48.9% |
| agentic_iterative_revision | 39.6% | - | 36.1% |
| agentic_planning_execution | 81.3% | - | 80.2% |
| beat_interpolation | 93.2% | 88.1% | 92.2% |
| beat_revision | 72.6% | 84.6% | 61.1% |
| constrained_continuation | 84.9% | 70.6% | 84.6% |
| critique_improvement | 60.0% | - | 60.9% |
| multi_beat_synthesis | 74.5% | 73.1% | 78.8% |
| theory_conversion | 79.9% | 73.8% | 83.4% |

## Cost Efficiency

*Note: Reasoning tokens (for CoT models) are billed but don't produce output, affecting cost efficiency.*

| Model | Gen Cost | Output Tokens | Reasoning % | $/1K Output |
|-------|----------|---------------|-------------|-------------|
| glm-5 | $0.0033 | 317 | 56.5% | $0.0104 |
| gpt-5.4 | $0.0128 | 471 | 31.8% | $0.0271 |
| mercury-2 | $0.0006 | 413 | 5.1% | $0.0013 |
| qwen3.5-27b | $0.0115 | 406 | 91.3% | $0.0283 |
| qwen3.5-flash-02-23 | $0.0015 | 391 | 88.5% | $0.0037 |
| gemini-3.1-flash-lite-preview | $0.0050 | 1,019 | 65.7% | $0.0049 |
| claude-opus-4.6 | $0.0226 | 552 | 19.9% | $0.0410 |
| gemini-3.1-flash-image-preview | $0.0057 | 474 | 72.8% | $0.0121 |
| deepseek-v3.2 | $0.1978 | 50,503 | 46.6% | $0.0039 |
| claude-opus-4.5 | $2.8457 | 66,128 | 34.5% | $0.0430 |
| step-3.5-flash | $0.0004 | 543 | 52.5% | $0.0008 |
| claude-sonnet-4.5 | $1.7390 | 67,672 | 32.4% | $0.0257 |
| claude-sonnet-4 | $1.5932 | 59,896 | 35.1% | $0.0266 |
| o3 | $0.9582 | 65,172 | 34.5% | $0.0147 |
| glm-4.7 | $0.6058 | 54,128 | 74.0% | $0.0112 |
| kimi-k2-thinking | $0.5782 | 38,833 | 82.0% | $0.0149 |
| gemini-3-flash-preview | $0.5896 | 74,378 | 49.6% | $0.0079 |
| minimax-m2.1 | $0.3793 | 78,392 | 42.2% | $0.0048 |
| claude-haiku-4.5 | $0.6956 | 65,063 | 38.6% | $0.0107 |
| o3-mini | $0.5620 | 54,722 | 41.7% | $0.0103 |
| deepseek-r1 | $0.4157 | 52,697 | 51.4% | $0.0079 |
| gemini-2.5-flash | $0.4177 | 60,183 | 50.4% | $0.0069 |
| gpt-4o | $0.8069 | 54,647 | 17.8% | $0.0148 |
| grok-4 | $1.8858 | 63,896 | 43.1% | $0.0295 |
| gemini-3-pro-preview | $2.1086 | 76,538 | 53.1% | $0.0275 |
| minimax-m2.5 | $0.0021 | 378 | 74.7% | $0.0055 |
| qwen3-235b-a22b | $0.2177 | 51,903 | 52.8% | $0.0042 |
| mistral-small-creative | $0.2119 | 99,682 | 8.2% | $0.0021 |
| gpt-5 | $1.6176 | 81,045 | 49.1% | $0.0200 |
| gpt-4o-mini | $0.1829 | 60,234 | 17.4% | $0.0030 |
| gpt-5.2 | $1.7564 | 99,368 | 19.7% | $0.0177 |
| gpt-5.1 | $1.5230 | 104,962 | 28.3% | $0.0145 |
| minimax-m2 | $0.3116 | 78,335 | 41.5% | $0.0040 |
| ministral-14b-2512 | $0.1906 | 86,964 | 12.1% | $0.0022 |
| llama-4-maverick | $0.1938 | 55,273 | 17.8% | $0.0035 |