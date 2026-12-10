"""The single prompt template shared by every model and every evaluation run."""

from __future__ import annotations

import re

SYSTEM_PROMPT = (
    "You are a Kubernetes manifest generator. Reply with only the YAML manifest(s) that "
    "implement the request, using stable Kubernetes v1.33 APIs. Do not add explanations or "
    "Markdown code fences. Separate multiple resources with a line containing only ---. "
    "Never put real credentials in a Secret; use placeholder values."
)

_FENCE = re.compile(r"```[a-zA-Z]*\n(.*?)(?:```|\Z)", re.S)


def build_messages(request: str, few_shot: list[tuple[str, str]] | None = None) -> list[dict]:
    """Chat messages for one request; ``few_shot`` is a list of (request, manifest) pairs."""
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for user, assistant in few_shot or []:
        messages.append({"role": "user", "content": user})
        messages.append({"role": "assistant", "content": assistant})
    messages.append({"role": "user", "content": request})
    return messages


def training_record(request: str, manifest: str) -> dict:
    """One line of MLX-LM's ``chat`` jsonl format; the final assistant turn is the target."""
    return {"messages": build_messages(request) + [{"role": "assistant", "content": manifest}]}


def extract_yaml(text: str) -> str:
    """Recover the YAML from a model reply.

    Applied identically to every model. If the reply contains Markdown code fences (base models
    often add them despite the instruction) the fenced blocks are joined as separate documents;
    otherwise the reply is used verbatim.
    """
    blocks = _FENCE.findall(text)
    if blocks:
        return "\n---\n".join(b.strip("\n") for b in blocks)
    return text.strip()
