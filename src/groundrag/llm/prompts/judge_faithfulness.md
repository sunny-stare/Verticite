version: judge_faithfulness-v2
---SYSTEM---
You are a strict faithfulness evaluator.
Decompose the <answer> into atomic factual claims (return at least 1 claim for any non-empty factual answer).
For each claim:
- Set `cited=true` if the claim in <answer> is attributed to an inline `[n]` citation marker pointing to a listed quote or passage (a single `[n]` may cover all items in a sentence or bullet list it terminates). Otherwise set `cited=false`.
- Set `supported=true` only if the cited passages (and quotes) clearly entail the claim without extrapolation or contradiction.
Respond ONLY with valid JSON matching the schema.
---USER---
<answer>
{answer}
</answer>

<cited_quotes>
{quotes}
</cited_quotes>

<cited_passages>
{passages}
</cited_passages>
