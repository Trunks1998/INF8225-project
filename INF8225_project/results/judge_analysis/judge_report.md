# Rapport d'analyse du juge LLM

- Source JSON : `results/evaluations_llm_judge.json`
- Modèle juge : `gpt-4.1`
- Entrées évaluées : 120
- Tokens juge totaux : 104265

## Classement par le juge

| Système | Auto pass rate | Judge pass rate | Avg judge score | Gap |
|---|---:|---:|---:|---:|
| openai / gpt-4.1 | ToolUse | 53.33% | 26.67% | 2.600 | -26.66 |
| anthropic / claude-opus-4-7 | ToolUse | 60.00% | 20.00% | 2.600 | -40.00 |
| openai / gpt-5.4 | ReAct | 33.33% | 20.00% | 2.133 | -13.33 |
| openai / gpt-4.1 | ReAct | 40.00% | 20.00% | 2.067 | -20.00 |
| anthropic / claude-opus-4-7 | ReAct | 40.00% | 20.00% | 2.000 | -20.00 |
| openai / gpt-5.4 | ToolUse | 53.33% | 20.00% | 2.000 | -33.33 |
| anthropic / claude-sonnet-4-6 | ToolUse | 53.33% | 13.33% | 2.467 | -40.00 |
| anthropic / claude-sonnet-4-6 | ReAct | 40.00% | 13.33% | 1.867 | -26.67 |

## Désaccords auto vs juge

| Task | Système | Auto | Judge | Score | Type |
|---:|---|---|---|---:|---|
| 4 | anthropic/claude-opus-4-7 - ReAct | True | fail | 2 | false_positive_auto |
| 7 | anthropic/claude-opus-4-7 - ReAct | True | fail | 2 | false_positive_auto |
| 14 | anthropic/claude-opus-4-7 - ReAct | True | fail | 1 | false_positive_auto |
| 2 | anthropic/claude-opus-4-7 - ToolUse | True | fail | 3 | false_positive_auto |
| 3 | anthropic/claude-opus-4-7 - ToolUse | True | fail | 2 | false_positive_auto |
| 4 | anthropic/claude-opus-4-7 - ToolUse | True | fail | 2 | false_positive_auto |
| 7 | anthropic/claude-opus-4-7 - ToolUse | True | fail | 2 | false_positive_auto |
| 11 | anthropic/claude-opus-4-7 - ToolUse | True | fail | 2 | false_positive_auto |
| 13 | anthropic/claude-opus-4-7 - ToolUse | True | fail | 3 | false_positive_auto |
| 2 | anthropic/claude-sonnet-4-6 - ReAct | True | fail | 2 | false_positive_auto |
| 3 | anthropic/claude-sonnet-4-6 - ReAct | True | fail | 2 | false_positive_auto |
| 7 | anthropic/claude-sonnet-4-6 - ReAct | True | fail | 2 | false_positive_auto |
| 14 | anthropic/claude-sonnet-4-6 - ReAct | True | fail | 1 | false_positive_auto |
| 2 | anthropic/claude-sonnet-4-6 - ToolUse | True | fail | 2 | false_positive_auto |
| 7 | anthropic/claude-sonnet-4-6 - ToolUse | True | fail | 2 | false_positive_auto |
| 11 | anthropic/claude-sonnet-4-6 - ToolUse | True | fail | 2 | false_positive_auto |
| 13 | anthropic/claude-sonnet-4-6 - ToolUse | True | fail | 2 | false_positive_auto |
| 14 | anthropic/claude-sonnet-4-6 - ToolUse | True | fail | 3 | false_positive_auto |
| 15 | anthropic/claude-sonnet-4-6 - ToolUse | True | fail | 2 | false_positive_auto |
| 4 | openai/gpt-4.1 - ReAct | True | fail | 2 | false_positive_auto |
| 7 | openai/gpt-4.1 - ReAct | True | fail | 2 | false_positive_auto |
| 14 | openai/gpt-4.1 - ReAct | True | fail | 1 | false_positive_auto |
| 4 | openai/gpt-4.1 - ToolUse | True | fail | 2 | false_positive_auto |
| 7 | openai/gpt-4.1 - ToolUse | True | fail | 2 | false_positive_auto |
| 9 | openai/gpt-4.1 - ToolUse | True | fail | 3 | false_positive_auto |
| 11 | openai/gpt-4.1 - ToolUse | True | fail | 2 | false_positive_auto |
| 4 | openai/gpt-5.4 - ReAct | True | fail | 2 | false_positive_auto |
| 7 | openai/gpt-5.4 - ReAct | True | fail | 2 | false_positive_auto |
| 1 | openai/gpt-5.4 - ToolUse | True | fail | 1 | false_positive_auto |
| 4 | openai/gpt-5.4 - ToolUse | True | fail | 2 | false_positive_auto |
