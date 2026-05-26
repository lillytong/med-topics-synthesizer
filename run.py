"""
med-insights pipeline entrypoint.

Usage:
    python run.py

Flow:
    Scrape → Harmonize → Pre-filter → Haiku filter → Enrich comments
    → Synthesize → Embed → Store → Cluster → Dashboard → Slack
"""

import asyncio
import json
import logging
import os
import sys
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
    stream=sys.stdout,
)
logger = logging.getLogger(__name__)

import config
from scrapers.reddit import scrape_all
from pipeline.harmonizer import harmonize
from pipeline.prefilter import prefilter
from pipeline.filter import llm_filter
from pipeline.synthesizer import synthesize_all, ThreadSummary, get_token_usage as synth_usage
from pipeline.filter import get_token_usage as filter_usage
from pipeline.embedder import embed_summaries
from store.chroma import upsert_summaries
from pipeline.clusterer import cluster
from dashboard.generate import generate as generate_dashboard
from output.report import save_json, save_markdown
from output.slack import notify


def _validate_startup() -> None:
    if not os.environ.get("ANTHROPIC_API_KEY"):
        raise SystemExit(
            "ANTHROPIC_API_KEY is not set. "
            "Add it to .env or export it in your shell before running."
        )


def _load_cache() -> set[str]:
    p = Path(config.CACHE_FILE)
    if p.exists():
        return set(json.loads(p.read_text()))
    return set()


def _save_cache(processed_ids: set[str]) -> None:
    Path(config.CACHE_FILE).parent.mkdir(parents=True, exist_ok=True)
    Path(config.CACHE_FILE).write_text(json.dumps(list(processed_ids)))


def main() -> None:
    _validate_startup()

    logger.info("=== med-insights ===")

    date_str = datetime.now().strftime("%Y-%m-%d")
    synthesis_checkpoint = Path(config.SYNTHESIS_DIR) / f"{date_str}.jsonl"

    processed_ids = _load_cache()
    stats: dict[str, int] = {}

    # Shortcut: if synthesis checkpoint exists, skip straight to embed
    if synthesis_checkpoint.exists():
        logger.info("[1-5/7] Checkpoint found — loading %s summaries directly...", date_str)
        summaries = [
            ThreadSummary(**json.loads(line))
            for line in synthesis_checkpoint.read_text().splitlines() if line
        ]
        logger.info("  %d summaries loaded", len(summaries))
    else:
        # 1. Scrape
        logger.info("[1/7] Scraping Reddit...")
        raw_posts = scrape_all(config.RAW_DATA_DIR)
        new_posts = [p for p in raw_posts if p["post_id"] not in processed_ids]
        logger.info("  %d total scraped, %d new (not previously processed)", len(raw_posts), len(new_posts))

        if not new_posts:
            logger.info("Nothing new to process.")
            return

        # 2. Harmonize
        logger.info("[2/7] Harmonizing...")
        posts = harmonize(new_posts)
        stats["raw"] = len(posts)
        logger.info("  %d posts", len(posts))

        # 3. Rule-based pre-filter
        logger.info("[3/7] Pre-filtering (rules)...")
        posts, prefilter_dropped = prefilter(posts)
        stats["after_prefilter"] = len(posts)
        logger.info("  kept %d, dropped %d", len(posts), len(prefilter_dropped))

        if not posts:
            logger.warning("All posts dropped at pre-filter stage.")
            return

        # 4. Haiku LLM filter (checkpointed per date)
        filter_checkpoint = Path(config.FILTER_DIR) / f"{date_str}.json"

        if filter_checkpoint.exists():
            kept_ids = set(json.loads(filter_checkpoint.read_text()))
            posts = [p for p in posts if p.post_id in kept_ids]
            logger.info("[4/7] Filtering (Haiku)... [cache] %d posts loaded", len(posts))
        else:
            logger.info("[4/7] Filtering (Haiku)...")
            posts, llm_dropped = llm_filter(posts)
            filter_checkpoint.parent.mkdir(parents=True, exist_ok=True)
            filter_checkpoint.write_text(json.dumps([p.post_id for p in posts]))
            logger.info("  kept %d, dropped %d", len(posts), len(llm_dropped))

        stats["after_llm_filter"] = len(posts)

        if not posts:
            logger.warning("All posts dropped at LLM filter stage.")
            return

        # 5. Synthesize
        logger.info("[5/7] Synthesizing %d threads (Sonnet)...", len(posts))
        summaries = asyncio.run(synthesize_all(posts))
        logger.info("  %d summaries generated", len(summaries))

    if not summaries:
        logger.warning("No summaries available — exiting without output.")
        return

    # 6. Embed
    logger.info("[6/7] Embedding %d summaries (bge-small)...", len(summaries))
    summaries = embed_summaries(summaries)
    logger.info("  Done — %d dims per summary", len(summaries[0].embedding))

    # 7. Store in vector DB
    logger.info("[7/7] Upserting to ChromaDB...")
    n_upserted = upsert_summaries(summaries)
    logger.info("  %d records upserted", n_upserted)

    # Save outputs
    json_path = save_json(summaries, config.OUTPUT_DIR)
    md_path = save_markdown(summaries, config.OUTPUT_DIR, stats)

    # Cache processed IDs so reruns skip them
    _save_cache(processed_ids | {s.post_id for s in summaries})

    # Cluster + dashboard
    logger.info("Clustering embeddings...")
    clusters = cluster()
    dashboard_path = generate_dashboard(clusters)
    logger.info("  Dashboard: %s", dashboard_path)

    # Notify Slack
    notify(summaries, stats, clusters)

    fu = filter_usage()
    su = synth_usage()
    total_tokens = fu["total_tokens"] + su["total_tokens"]
    logger.info("Done.")
    logger.info("  JSON:     %s", json_path)
    logger.info("  Markdown: %s", md_path)
    logger.info("  Pipeline stats: %s", stats)
    logger.info(
        "  Token usage — filter: %d (%d in / %d out)  synthesis: %d (%d in / %d out)  total: %d",
        fu["total_tokens"], fu["input_tokens"], fu["output_tokens"],
        su["total_tokens"], su["input_tokens"], su["output_tokens"],
        total_tokens,
    )


if __name__ == "__main__":
    main()
