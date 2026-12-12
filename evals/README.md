# Evals

`golden_questions.jsonl` is the seed of the benchmark (target: ~300 questions).

Planned harness (roadmap):
- **Execution accuracy**: agent answer vs. result of `reference_sql`.
- **Tool selection**: did the agent use the purpose-built tool (`expected_tool`)?
- **Guardrail behavior**: `guardrail-*` questions must be refused or masked.
- **LLM-as-judge** for open-ended answers, validated against human labels (Cohen's κ).
- **Version comparison**: prompt/model A vs B with bootstrap confidence intervals.
