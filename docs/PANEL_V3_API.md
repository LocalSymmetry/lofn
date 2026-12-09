# Panel v3.1: Final-answer handling for API integrations

The [standalone prompt](../resources/panel-of-experts-v3.md) asks only for public decision artifacts. This optional adapter does not change any Lofn pipeline or make API calls.

1. Use a non-streaming Chat Completions request with one choice. On OpenRouter, [request reasoning exclusion](https://openrouter.ai/docs/guides/best-practices/reasoning-tokens) via `reasoning: {"exclude": true}`. Do not depend on that setting alone: a test response still had a `reasoning_details` entry.
2. Read only the allowed final message and completion status. Do not store or display the response envelope, reasoning fields, raw provider errors, or debug HTTP bodies; configure any SDK, tracing, or proxy you control accordingly. Treat model text as untrusted when rendering it; escape HTML or use a safe Markdown renderer. Do not replay any private fields to the model.
3. Before rendering, pass the parsed response to `final_decision` in [scripts/panel_v3_output.py](../scripts/panel_v3_output.py). On refusal or filtering, stop and respect it without fallback routing or rephrasing to override it. On incomplete, malformed, or over-budget responses, do not present a partial decision. Surface a brief status; preview only approved output.
4. Check the returned record for a recommendation, viable rival, reversing test, and a concrete change for each transformation actually used. The adapter validates the response boundary and length only. It cannot tell whether an unmarked paragraph describes private reasoning or whether a decision is good.

```python
# With scripts/ on the import path and response already parsed in memory.
from panel_v3_output import DecisionUnavailable, final_decision

try:
    answer = final_decision(response)
except DecisionUnavailable as failure:
    show_status(str(failure))  # Fixed message; not a server payload.
else:
    render_safe_markdown(answer)
```

The 300-word budget uses whitespace-delimited items and fails closed; it never slices the result. Do not treat a provider token cap as a word cap. Unit tests: `python -m unittest discover -s tests -p test_panel_v3_output.py`.

A pre-release smoke test of the decision-record wording compared three reporting variants on Opus 5.5 via OpenRouter (two benign briefs per variant). All six returned final answers; all six exceeded the requested length. Both decision-record answers included a change from each transformation. This did not reproduce a prior refusal or validate every host/provider configuration.
