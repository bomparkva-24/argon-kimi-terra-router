# Argon / Kimi / Terra Router

One API key, three models, configurable routing.

Send text tasks to **GPT-6.1 Terra**, **Kimi K3.1 Pro**, or **Gemini 4 Argon** through CometAPI. Try the next model when a request fails or your validation function rejects the answer.

## Default routing

| Task | First choice | Fallback order |
|---|---|---|
| General text tasks | GPT-6.1 Terra | Kimi → Argon |
| Code generation | Kimi K3.1 Pro | Argon |
| Long documents | Gemini 4 Argon | Terra |

These are starting rules, not benchmark-backed guarantees. Adjust them using results from your own workloads.

Prompts longer than 800,000 characters use the long-document route. This is a routing heuristic, not a token count or context-limit check.

## Setup

Requires Python 3.10+ and a CometAPI key.

```bash
pip install --upgrade openai requests
export COMETAPI_KEY="your_key_here"
```

Save the library below as `router.py`.

Confirm current model IDs and endpoint support before running.

## Use

### General text

```python
from router import route

model, answer = route(
    "Summarize this email in one line: "
    "The launch has moved to Friday. Please finish review by Thursday."
)

print(f"Model: {model}")
print(answer)
```

### Long documents

```python
from pathlib import Path
from router import route

document = Path("big_contract.txt").read_text(encoding="utf-8")

model, answer = route(
    document + "\n\nList the main risks and cite section headings.",
    kind="long_doc",
)

print(f"Model: {model}")
print(answer)
```

### Code with a basic structural check

```python
import ast

from router import route


def contains_function(text):
    # This example requests raw Python without Markdown fences.
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return False

    return any(
        isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        for node in tree.body
    )


model, answer = route(
    "Write a Python function that parses ISO dates. "
    "Return only Python source, without Markdown fences.",
    kind="code",
    check=contains_function,
)

print(f"Model: {model}")
print(answer)
```

The structural check confirms that the output parses and contains a function. It does not establish correctness.

## Library (`router.py`)

```python
import os
from collections.abc import Callable

import requests
from openai import OpenAI

BASE_URL = "https://api.cometapi.com/v1"
ARGON_URL = (
    "https://api.cometapi.com/v1beta/models/"
    "gemini-4-argon:generateContent"
)

LONG_CHARS = 800_000
MAX_OUTPUT_TOKENS = 6000
TIMEOUT = 900


def plan(prompt: str, kind: str) -> list[str]:
    if kind not in {"general", "code", "long_doc"}:
        raise ValueError("kind must be general, code, or long_doc")

    if kind == "long_doc" or len(prompt) > LONG_CHARS:
        return ["argon", "terra"]

    if kind == "code":
        return ["kimi", "argon"]

    return ["terra", "kimi", "argon"]


def terra(client: OpenAI, prompt: str) -> str:
    response = client.responses.create(
        model="gpt-6.1-terra",
        input=prompt,
        max_output_tokens=MAX_OUTPUT_TOKENS,
    )

    if response.status != "completed":
        raise RuntimeError("Terra response did not complete")

    return response.output_text or ""


def kimi(client: OpenAI, prompt: str) -> str:
    response = client.chat.completions.create(
        model="kimi-k3.1-pro",
        messages=[{"role": "user", "content": prompt}],
        max_tokens=MAX_OUTPUT_TOKENS,
    )

    if not response.choices:
        raise RuntimeError("Kimi returned no choices")

    choice = response.choices[0]
    if choice.finish_reason != "stop":
        raise RuntimeError("Kimi response did not finish normally")

    return choice.message.content or ""


def argon(
    session: requests.Session,
    api_key: str,
    prompt: str,
) -> str:
    response = session.post(
        ARGON_URL,
        headers={
            "x-goog-api-key": api_key,
            "Content-Type": "application/json",
        },
        json={
            "contents": [{
                "role": "user",
                "parts": [{"text": prompt}],
            }],
            "generationConfig": {
                "maxOutputTokens": MAX_OUTPUT_TOKENS,
            },
        },
        timeout=TIMEOUT,
    )
    response.raise_for_status()

    payload = response.json()
    candidates = payload.get("candidates", [])
    if not candidates:
        raise RuntimeError("Argon returned no candidates")

    candidate = candidates[0]
    if candidate.get("finishReason") != "STOP":
        raise RuntimeError("Argon response did not finish normally")

    return "\n".join(
        part["text"]
        for part in candidate.get("content", {}).get("parts", [])
        if part.get("text") and not part.get("thought", False)
    )


def route(
    prompt: str,
    kind: str = "general",
    check: Callable[[str], bool] | None = None,
) -> tuple[str, str]:
    """Return (model_alias, accepted_answer), or raise RuntimeError."""

    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("prompt must be a nonempty string")

    order = plan(prompt, kind)

    api_key = os.environ.get("COMETAPI_KEY")
    if not api_key:
        raise RuntimeError("Set COMETAPI_KEY before calling route")

    failures = []

    # Disable SDK retries so each planned model is attempted once.
    with OpenAI(
        base_url=BASE_URL,
        api_key=api_key,
        timeout=TIMEOUT,
        max_retries=0,
    ) as client, requests.Session() as session:
        models = {
            "terra": lambda: terra(client, prompt),
            "kimi": lambda: kimi(client, prompt),
            "argon": lambda: argon(session, api_key, prompt),
        }

        for name in order:
            try:
                answer = models[name]()
            except Exception as error:
                # Avoid including provider response bodies or prompts
                # in the final error message.
                failures.append(
                    f"{name}: request failed ({type(error).__name__})"
                )
                continue

            if not answer.strip():
                failures.append(f"{name}: empty answer")
                continue

            if check is not None:
                try:
                    accepted = bool(check(answer))
                except Exception as error:
                    raise RuntimeError(
                        "Validation callback failed "
                        f"({type(error).__name__})"
                    ) from None

                if not accepted:
                    failures.append(f"{name}: validation rejected answer")
                    continue

            return name, answer

    raise RuntimeError(
        "No model produced an accepted answer. " + "; ".join(failures)
    )
```

## Validation and fallback

Without a custom `check`, the router accepts the first nonempty, normally completed answer.

Use a validator appropriate to your task:

- Parse and validate JSON against a schema.
- Check that required fields or source references are present.
- Verify reported totals against independently computed values.
- Test generated code in an appropriately isolated environment.

A validation callback error stops routing so a broken validator is not mistaken for a model failure.

Each fallback receives the original prompt. Previous answers are not passed between models.

## Scope and costs

- This implementation accepts text only. It does not upload PDFs, screenshots, audio, or video.
- Fallback is another attempt, not a guarantee of higher quality.
- Each attempted request may incur charges, including requests whose answers fail validation.
- A timed-out request may still have been processed and billed.
- The router has no total spending cap.
- Different models have different context limits. A prompt accepted by one may be rejected by another.
- Long documents are not chunked or automatically shortened.

## Make it yours

- Change `plan()` to match your workload.
- Update model IDs and output limits for your endpoint.
- Record model choice, validation results, latency, and token usage to compare routes.
- Keep stable instructions before changing content where practical. Cached billing depends on provider support.
- Confirm that your data may be sent to every provider in the fallback chain.

## Links

- [Gemini 4 Argon — model details and pricing](https://www.cometapi.com/models/google/gemini-4-argon/?utm_source=github&utm_medium=distribution&utm_campaign=bom&utm_content=gemini-4-argon)
- [Kimi K3.1 Pro — model details and pricing](https://www.cometapi.com/models/moonshotai/kimi-k3-1-pro/?utm_source=github&utm_medium=distribution&utm_campaign=bom&utm_content=kimi-k3-1-pro)
- [GPT-6.1 Terra — model details and pricing](https://www.cometapi.com/models/openai/gpt-6-1-terra/?utm_source=github&utm_medium=distribution&utm_campaign=bom&utm_content=gpt-6-1-terra)
- [CometAPI documentation](https://apidoc.cometapi.com)

## License

MIT. Add a `LICENSE` file containing the full MIT license text.

*Disclosure: links to CometAPI may be affiliate links.*
