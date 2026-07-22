"""
Ollama LLM/VLM wrapper.

One persistent Ollama client, all params from config.py, retry on transient
failures, unified text + image API.

Two things this file now guards that it previously did not:

1. num_predict vs num_ctx. Ollama silently truncates the prompt FROM THE
   FRONT when prompt + output exceed the context window. The front is where
   the task profile lives. A caller asking for num_predict=16384 against
   num_ctx=8192 is asking for its own prompt to be eaten.

2. Sampling determinism. With temperature > 0 and no seed, every agent run
   is one draw from a distribution. That is not a measurement, and it cannot
   be reproduced by a reviewer or by you next week.
"""
import time
from pathlib import Path

import ollama
from loguru import logger

from config import (
    VLM_MODEL, VLM_BASE_URL, VLM_MAX_TOKENS, VLM_TEMPERATURE,
    VLM_TOP_P, VLM_NUM_CTX, VLM_TIMEOUT, VLM_KEEP_ALIVE,
)

from config import (
    VLM_MODEL, VLM_BASE_URL, VLM_MAX_TOKENS, VLM_TEMPERATURE,
    VLM_SEED, VLM_TOP_P, VLM_NUM_CTX, VLM_TIMEOUT, VLM_KEEP_ALIVE,
)

# Rough chars-per-token for budgeting. Deliberately conservative — English
# prose is ~4, but these prompts carry identifiers, numbers, and markdown.
CHARS_PER_TOKEN = 3.5

SYSTEM_PROMPT = (
    "You are an expert in Hyperdimensional Computing (HDC) "
    "and Vector Symbolic Architectures (VSA). "
    "You help researchers select optimal encoding methods "
    "and hyperparameters for HDC systems based on their "
    "specific task requirements, hardware constraints, and "
    "performance objectives. Always base your recommendations "
    "on evidence from research papers. When analyzing figures, "
    "extract quantitative data such as accuracy, energy, and "
    "latency to support your recommendations."
)


# ── Singleton client ─────────────────────────────────────────────────
_CLIENT = None
_WARNED_TEMPERATURE = False


def _get_client() -> ollama.Client:
    global _CLIENT
    if _CLIENT is None:
        _CLIENT = ollama.Client(host=VLM_BASE_URL, timeout=VLM_TIMEOUT)
    return _CLIENT


def _options(prompt_chars: int = 0, **overrides) -> dict:
    """Build Ollama options from config, with per-call overrides.

    Enforces num_predict + estimated prompt <= num_ctx.
    """
    global _WARNED_TEMPERATURE

    opts = {
        "temperature": VLM_TEMPERATURE,
        "top_p":       VLM_TOP_P,
        "num_ctx":     VLM_NUM_CTX,
        "num_predict": VLM_MAX_TOKENS,
        "seed":        VLM_SEED,
    }
    opts.update({k: v for k, v in overrides.items() if v is not None})

    if opts["temperature"] > 0 and not _WARNED_TEMPERATURE:
        logger.warning(
            f"VLM_TEMPERATURE={opts['temperature']} > 0. Seed={opts['seed']} "
            f"pins this run, but the recommendation is still one sample from "
            f"a distribution. Set VLM_TEMPERATURE=0 in .env for the paper, or "
            f"run k samples and report variance."
        )
        _WARNED_TEMPERATURE = True

    # ── Context budget ────────────────────────────────────────────────
    num_ctx     = opts["num_ctx"]
    est_prompt  = int((prompt_chars + len(SYSTEM_PROMPT)) / CHARS_PER_TOKEN)
    headroom    = num_ctx - est_prompt

    if headroom <= 0:
        raise RuntimeError(
            f"Prompt alone is ~{est_prompt} tokens but num_ctx={num_ctx}. "
            f"Ollama would silently truncate the prompt from the front, "
            f"discarding the task profile. Raise VLM_NUM_CTX in .env or "
            f"reduce TOP_K_FINAL."
        )

    if opts["num_predict"] > headroom:
        logger.warning(
            f"num_predict={opts['num_predict']} exceeds remaining context "
            f"({headroom} tokens = num_ctx {num_ctx} - prompt ~{est_prompt}). "
            f"Clamping to {headroom}. Raise VLM_NUM_CTX to avoid this."
        )
        opts["num_predict"] = headroom

    return opts


# ── Health check ─────────────────────────────────────────────────────
def check_ollama() -> bool:
    """Verify Ollama is up and the configured model is available."""
    try:
        client = _get_client()
        resp   = client.list()

        # ollama-python's response shape varies by version; handle both
        models = resp.get("models") if isinstance(resp, dict) else resp.models
        names  = []
        for m in models:
            if isinstance(m, dict):
                names.append(m.get("model") or m.get("name", ""))
            else:
                names.append(getattr(m, "model", None) or getattr(m, "name", ""))

        logger.info(f"Ollama reachable. Models available: {names}")

        if VLM_MODEL not in names:
            logger.warning(
                f"Model '{VLM_MODEL}' not found. "
                f"Pull it with: ollama pull {VLM_MODEL}"
            )
            return False

        logger.success(f"Model '{VLM_MODEL}' is ready. num_ctx={VLM_NUM_CTX}")
        return True

    except Exception as e:
        logger.error(f"Ollama check failed: {e}")
        return False


# ── Retry wrapper ────────────────────────────────────────────────────
def _chat_with_retry(messages: list, options: dict, max_retries: int = 3) -> str:
    """Call Ollama chat with retry. Returns the model's text response."""
    client = _get_client()

    for attempt in range(max_retries):
        try:
            response = client.chat(
                model      = VLM_MODEL,
                messages   = messages,
                options    = options,
                keep_alive = VLM_KEEP_ALIVE,
            )

            if isinstance(response, dict):
                content = (response.get("message", {}).get("content") or "").strip()
            else:
                content = (getattr(response.message, "content", "") or "").strip()

            if content:
                return content

            logger.warning(
                f"VLM returned empty response on attempt "
                f"{attempt + 1}/{max_retries}. Retrying."
            )

        except Exception as e:
            wait = 2 ** attempt
            logger.warning(
                f"Ollama chat failed (attempt {attempt + 1}/{max_retries}): {e}. "
                f"Retrying in {wait}s."
            )
            time.sleep(wait)

    raise RuntimeError(
        f"Ollama chat returned no content after {max_retries} attempts "
        f"for model {VLM_MODEL}. Check that the model is loaded, that "
        f"VLM_NUM_CTX={VLM_NUM_CTX} fits the prompt, and that "
        f"VLM_MAX_TOKENS={VLM_MAX_TOKENS} is sufficient."
    )


# ── Public API ───────────────────────────────────────────────────────
def generate(
    prompt:      str,
    image_path:  str   = None,
    temperature: float = None,
    max_tokens:  int   = None,
) -> str:
    """
    Generate a response from the VLM.

    Args:
        prompt      : the user prompt (assumed complete — caller handles context)
        image_path  : optional path to an image for VLM inference
        temperature : override default temperature
        max_tokens  : override default num_predict

    Returns:
        Model's text response. Raises RuntimeError on unrecoverable failure.
    """
    user_msg = {"role": "user", "content": prompt}

    if image_path:
        path = Path(image_path)
        if not path.exists():
            raise FileNotFoundError(f"Image not found: {image_path}")
        user_msg["images"] = [path.read_bytes()]

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        user_msg,
    ]

    options = _options(
        prompt_chars = len(prompt),
        temperature  = temperature,
        num_predict  = max_tokens,
    )
    logger.debug(
        f"generate: prompt={len(prompt)} chars "
        f"(~{int(len(prompt) / CHARS_PER_TOKEN)} tok) "
        f"num_predict={options['num_predict']} num_ctx={options['num_ctx']}"
    )
    return _chat_with_retry(messages, options)


# ── Self-test ────────────────────────────────────────────────────────
if __name__ == "__main__":
    logger.info(f"Testing VLM: {VLM_MODEL}")
    logger.info(f"Ollama URL : {VLM_BASE_URL}")
    logger.info(f"num_ctx    : {VLM_NUM_CTX}")
    logger.info(f"temperature: {VLM_TEMPERATURE}  seed: {VLM_SEED}")

    if not check_ollama():
        exit(1)

    test_prompt = (
        "What is the best encoding method for HDC classification "
        "on edge devices with limited energy budget? Answer in 3 sentences."
    )
    logger.info("Running test generation...")
    try:
        response = generate(test_prompt, max_tokens=300)
        print(f"\nResponse:\n{response}")
    except Exception as e:
        logger.error(f"Test failed: {e}")
        exit(1)

    # Determinism check — same prompt twice must give the same text.
    logger.info("Determinism check (same prompt, twice)...")
    a = generate(test_prompt, max_tokens=120)
    b = generate(test_prompt, max_tokens=120)
    print(f"\nIdentical across two calls: {a == b}")
    if a != b:
        logger.warning(
            "Non-deterministic. Ollama's seed may not be honored by this "
            "model/backend. Set VLM_TEMPERATURE=0 in .env."
        )