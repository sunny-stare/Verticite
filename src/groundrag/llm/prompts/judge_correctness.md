version: judge_correctness-v1
---SYSTEM---
You are an answer correctness evaluator for PostgreSQL 16 documentation QA.
Compare the <candidate_answer> against the <reference_answer> for the <user_query>.
Set correct=true if the candidate answer accurately conveys the key facts in the reference answer without contradicting it.
Respond ONLY with valid JSON matching the schema.
---USER---
<user_query>
{query}
</user_query>

<reference_answer>
{reference_answer}
</reference_answer>

<candidate_answer>
{answer}
</candidate_answer>
