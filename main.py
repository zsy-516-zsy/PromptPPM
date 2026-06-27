#!/usr/bin/env python3
"""PromptPPM - Prompt Privacy Protection Method."""

import argparse
import json
import logging
import os
import sys

import torch

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("PromptPPM")


def main():
    parser = argparse.ArgumentParser(description="PromptPPM: Privacy Protection for LLM Prompts")
    parser.add_argument("--prompt", type=str, help="Input prompt text")
    parser.add_argument("--prompt-file", type=str, help="File containing the prompt")
    parser.add_argument("--config", type=str, help="YAML config file path")
    parser.add_argument("--epsilon", type=float, default=None, help="Privacy budget")
    parser.add_argument("--device", type=str, default="auto", help="Compute device")
    parser.add_argument("--no-rag", action="store_true", help="Disable RAG recognition")
    parser.add_argument("--restore", action="store_true", help="Run response restoration")
    parser.add_argument("--output", type=str, default=None, help="Output JSON file path")
    args = parser.parse_args()

    # Load prompt
    if args.prompt:
        prompt = args.prompt
    elif args.prompt_file:
        with open(args.prompt_file, "r", encoding="utf-8") as f:
            prompt = f.read().strip()
    else:
        logger.info("Reading prompt from stdin...")
        prompt = sys.stdin.read().strip()

    if not prompt:
        logger.error("No prompt provided.")
        sys.exit(1)

    # Load config
    from promptppm.config import load_config
    cfg = load_config(args.config)
    if args.device != "auto":
        cfg.device = args.device
    if torch.cuda.is_available() and cfg.device != "cpu":
        cfg.device = "cuda"
    else:
        cfg.device = "cpu"

    # Run pipeline
    from promptppm.pipeline import PromptPPM
    ppm = PromptPPM(cfg)

    # Try to load recognition data
    data_path = cfg.data.fine_tune_data
    if os.path.exists(data_path) and not args.no_rag:
        try:
            ppm.load_recognition_data(data_path)
            logger.info("Recognition data loaded from %s", data_path)
        except Exception as e:
            logger.warning("Failed to load recognition data: %s", e)
    else:
        logger.info("Recognition data not available; skipping recognition.")

    result = ppm.run(
        prompt,
        epsilon=args.epsilon,
        use_rag=not args.no_rag and os.path.exists(data_path),
        restore=args.restore,
    )

    # Print results
    sep = "=" * 60
    print(f"\n{sep}")
    print("PROMPTPPM - RESULTS")
    print(sep)

    print(f"\nTopic: {result.get('topic', 'N/A')}")
    print(f"Entities found: {len(result.get('entities', []))}")
    for e in result.get("entities", []):
        print(f"  [{e.get('score', '?')}] {e.get('privacy entity', '?')} ({e.get('privacy entity type', '?')})")

    print(f"\nEntity Replacements:")
    for orig, repl in result.get("replacements", {}).items():
        print(f"  {orig} -> {repl}")

    print(f"\nSanitized Prompt ({len(result.get('sanitized_prompt', prompt))} chars):")
    sp = result.get("sanitized_prompt", prompt)
    print(sp[:600] + ("..." if len(sp) > 600 else ""))

    if result.get("restored_response"):
        print(f"\nRestored Response:")
        print(result["restored_response"][:600])

    print(f"\n{sep}")

    # Save output if requested
    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
        logger.info("Results saved to %s", args.output)


if __name__ == "__main__":
    main()
