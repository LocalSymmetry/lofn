"""Final-answer boundary for one non-streaming Chat Completions response."""
import re

# Defense in depth; this is not a semantic classifier.
_PRIVATE_TAG = re.compile(r"<\s*/?\s*(?:think(?:ing)?|analysis|reasoning|scratchpad)\b", re.I)


class DecisionUnavailable(ValueError):
    """No complete public decision may be presented."""


def final_decision(response, *, max_words=300):
    """Return only length-checked assistant content, or raise a fixed error."""
    if type(max_words) is not int or max_words < 1:
        raise ValueError("max_words must be a positive integer.")
    if not isinstance(response, dict):
        raise DecisionUnavailable("Invalid panel response.")
    if response.get("error") is not None:
        raise DecisionUnavailable("The provider did not return a decision.")
    choices = response.get("choices")
    if not isinstance(choices, list) or len(choices) != 1 or not isinstance(choices[0], dict):
        raise DecisionUnavailable("Expected one complete panel response.")
    choice = choices[0]
    message = choice.get("message")
    if not isinstance(message, dict) or message.get("role") != "assistant":
        raise DecisionUnavailable("No final assistant response was available.")
    if message.get("refusal") or choice.get("finish_reason") == "content_filter":
        raise DecisionUnavailable("The provider declined or filtered the request.")
    if choice.get("finish_reason") != "stop" or choice.get("error") is not None:
        raise DecisionUnavailable("The panel response did not finish normally.")
    if message.get("tool_calls") or message.get("function_call"):
        raise DecisionUnavailable("The panel did not return a final text decision.")
    content = message.get("content")
    if not isinstance(content, str) or not content.strip():
        raise DecisionUnavailable("No final text decision was available.")
    if _PRIVATE_TAG.search(content):
        raise DecisionUnavailable("The response did not meet the final-answer format.")
    if len(content.split()) > max_words:
        raise DecisionUnavailable("The decision exceeded the word budget.")
    return content.strip()
