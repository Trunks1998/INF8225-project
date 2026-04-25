# Rapport d'analyse v2

- Source : `results/benchmark_20260419_020632.json`
- Systèmes comparés : 8

## Classement final

| Rang | Système | Succès (%) | Coût total | Temps moyen | Tokens totaux | Efficacité |
|---:|---|---:|---:|---:|---:|---:|
| 1 | anthropic / claude-opus-4-7 | ToolUse | 60.00 | $4.4591 | 34.72s | 168,403 | 0.0311 |
| 2 | openai / gpt-4.1 | ToolUse | 53.33 | $0.3949 | 13.17s | 116,772 | 0.1109 |
| 3 | openai / gpt-5.4 | ToolUse | 53.33 | $0.7320 | 25.66s | 121,975 | 0.0706 |
| 4 | anthropic / claude-sonnet-4-6 | ToolUse | 53.33 | $0.8342 | 38.18s | 150,520 | 0.0584 |
| 5 | openai / gpt-4.1 | ReAct | 40.00 | $0.2268 | 9.50s | 64,848 | 0.1266 |
| 6 | anthropic / claude-sonnet-4-6 | ReAct | 40.00 | $0.4491 | 29.26s | 74,893 | 0.0687 |
| 7 | anthropic / claude-opus-4-7 | ReAct | 40.00 | $2.2477 | 25.98s | 81,742 | 0.0339 |
| 8 | openai / gpt-5.4 | ReAct | 33.33 | $0.3911 | 17.29s | 66,505 | 0.0708 |

## Résumé par modèle

| Modèle | Succès (%) | Coût total | Temps total | Tokens totaux |
|---|---:|---:|---:|---:|
| anthropic / claude-opus-4-7 | 50.00 | $6.7068 | 910.56s | 250,145 |
| openai / gpt-4.1 | 46.67 | $0.6217 | 340.01s | 181,620 |
| anthropic / claude-sonnet-4-6 | 46.67 | $1.2833 | 1011.57s | 225,413 |
| openai / gpt-5.4 | 43.33 | $1.1231 | 644.35s | 188,480 |
