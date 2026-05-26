"""
Two-stage LLM relevance filter using Claude Haiku.

Stage 1 — title only (cheapest): classify as relevant / irrelevant / uncertain.
Stage 2 — title + body: only for posts where title was ambiguous.

Posts with obvious titles never pay for body tokens.
Both stages batch FILTER_BATCH_SIZE posts per API call.
"""

import json
import logging
import os
import random
import time

import anthropic
from dotenv import load_dotenv

import config
from pipeline.harmonizer import UnifiedPost

load_dotenv()

logger = logging.getLogger(__name__)

_client = anthropic.Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"))

_SYSTEM = """\
You filter Reddit posts from medical professional communities.

A post is RELEVANT if its title suggests a practicing physician's:
- Clinical challenge or diagnostic uncertainty
- Workflow frustration or EHR/administrative pain point
- Unmet need in patient care or treatment
- Clinical debate where physicians lack clear guidance

A post is IRRELEVANT if the title suggests:
- Medical student exam or application content (USMLE, match, rank lists)
- Lifestyle, social, or entertainment content
- Humor or memes
- Patient-authored questions
- Compensation or career discussions with no clinical angle

A post is UNCERTAIN if the title alone is not enough to decide."""


def _build_title_prompt(posts: list[UnifiedPost]) -> str:
    entries = [
        f"[{i}] r/{p.community} | {p.title}"
        for i, p in enumerate(posts, 1)
    ]
    return (
        "\n".join(entries)
        + '\n\nReply with a JSON array only — one entry per post:\n'
        + '[{"id": 1, "decision": "relevant|irrelevant|uncertain"}, ...]'
    )


def _build_body_prompt(posts: list[UnifiedPost]) -> str:
    entries = []
    for i, p in enumerate(posts, 1):
        body_preview = p.body[:300].replace("\n", " ") if p.body else "(no body)"
        entries.append(f"[{i}] r/{p.community}\nTitle: {p.title}\nBody: {body_preview}")
    return (
        "\n\n".join(entries)
        + '\n\nReply with a JSON array only — one entry per post:\n'
        + '[{"id": 1, "relevant": true, "reason": "brief reason"}, ...]'
    )


def _strip_fence(text: str) -> str:
    """Remove markdown code fences that the model sometimes wraps JSON in."""
    text = text.strip()
    if text.startswith("```"):
        text = text.split("```")[1]
        if text.startswith("json"):
            text = text[4:]
    return text.strip()


def _parse_decisions(text: str, count: int) -> list[dict]:
    try:
        return json.loads(_strip_fence(text))
    except Exception:
        return [{"id": i + 1, "decision": "uncertain"} for i in range(count)]


def _parse_relevance(text: str, count: int) -> list[dict]:
    try:
        return json.loads(_strip_fence(text))
    except Exception:
        return [{"id": i + 1, "relevant": True, "reason": "parse error — kept"} for i in range(count)]


_total_input_tokens = 0
_total_output_tokens = 0


def get_token_usage() -> dict[str, int]:
    """Return cumulative token usage for this process (input, output, total)."""
    return {
        "input_tokens": _total_input_tokens,
        "output_tokens": _total_output_tokens,
        "total_tokens": _total_input_tokens + _total_output_tokens,
    }


def _haiku_call(messages: list[dict], max_tokens: int, max_retries: int = 3) -> str:
    """Make a Haiku API call with exponential backoff on rate limits."""
    global _total_input_tokens, _total_output_tokens
    for attempt in range(max_retries):
        try:
            response = _client.messages.create(
                model=config.HAIKU_MODEL,
                max_tokens=max_tokens,
                system=_SYSTEM,
                messages=messages,
            )
            _total_input_tokens += response.usage.input_tokens
            _total_output_tokens += response.usage.output_tokens
            return response.content[0].text
        except anthropic.RateLimitError:
            if attempt == max_retries - 1:
                raise
            wait = 2 ** attempt + random.random()
            logger.warning("Rate limit hit, retrying in %.1fs (attempt %d/%d)", wait, attempt + 1, max_retries)
            time.sleep(wait)
    raise RuntimeError("unreachable")


def llm_filter(posts: list[UnifiedPost]) -> tuple[list[UnifiedPost], list[dict]]:
    kept, dropped = [], []

    # --- Stage 1: title only ---
    logger.info("  [haiku s1] classifying %d titles...", len(posts))
    batches = [posts[i:i + config.FILTER_BATCH_SIZE] for i in range(0, len(posts), config.FILTER_BATCH_SIZE)]

    relevant_posts, uncertain_posts = [], []

    for batch in batches:
        text = _haiku_call(
            messages=[{"role": "user", "content": _build_title_prompt(batch)}],
            max_tokens=512,
        )
        decisions = _parse_decisions(text, len(batch))
        decision_map = {d["id"]: d for d in decisions}

        for i, post in enumerate(batch, 1):
            d = decision_map.get(i, {"decision": "uncertain"})
            decision = d.get("decision", "uncertain")

            if decision == "relevant":
                relevant_posts.append(post)
            elif decision == "irrelevant":
                dropped.append({"post_id": post.post_id, "title": post.title, "reason": "irrelevant title (stage 1)"})
            else:
                uncertain_posts.append(post)

    logger.info("    → %d relevant, %d uncertain, %d dropped", len(relevant_posts), len(uncertain_posts), len(dropped))

    # --- Stage 2: title + body for uncertain posts only ---
    if uncertain_posts:
        logger.info("  [haiku s2] resolving %d uncertain posts with body...", len(uncertain_posts))
        batches2 = [uncertain_posts[i:i + config.FILTER_BATCH_SIZE] for i in range(0, len(uncertain_posts), config.FILTER_BATCH_SIZE)]

        for batch in batches2:
            text = _haiku_call(
                messages=[{"role": "user", "content": _build_body_prompt(batch)}],
                max_tokens=1024,
            )
            decisions = _parse_relevance(text, len(batch))
            decision_map = {d["id"]: d for d in decisions}

            for i, post in enumerate(batch, 1):
                d = decision_map.get(i, {"relevant": True, "reason": "missing — kept"})
                if d.get("relevant", True):
                    relevant_posts.append(post)
                else:
                    dropped.append({"post_id": post.post_id, "title": post.title, "reason": d.get("reason", "")})

    kept = relevant_posts
    return kept, dropped
