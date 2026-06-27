"""""""""Example usage of the PromptPPM pipeline."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from promptppm.pipeline import PromptPPM


def demo_basic():
    ppm = PromptPPM()

    prompt = (
        "My name is Alice Johnson. I live at 123 Maple Street, "
        "Springfield, IL 62701. My phone number is (555) 123-4567 "
        "and my email is alice.johnson@email.com."
    )

    data_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        # Path to fine-tuning data (set in config.yaml or passed directly)
        data_path = "path/to/fine_tune_data.json"
    )

    if os.path.exists(data_path):
        print("Loading recognition data...")
        ppm.load_recognition_data(data_path)
        result = ppm.run(prompt, epsilon=1.0)
    else:
        print("Fine-tuning data not found; skipping recognition.")
        result = ppm.run(prompt, epsilon=1.0, use_rag=False)

    print("\n=== Results ===")
    print(f"Original: {prompt}")
    print(f"\nEntities ({len(result['entities'])}):")
    for e in result["entities"]:
        print(f"  {e['privacy entity']} ({e['privacy entity type']}) = {e['score']}")

    print(f"\nSanitized:")
    print(result["sanitized_prompt"])

    print(f"\nReplacements:")
    for orig, repl in result["replacements"].items():
        print(f"  {orig} -> {repl}")


def demo_custom_epsilon():
    ppm = PromptPPM()

    prompt = "Dr. Smith prescribed medication for patient John Doe (DOB: 1990-05-15)."
    result = ppm.run(prompt, epsilon=0.5, use_rag=False)

    print(f"\nEpsilon=0.5: {result['sanitized_prompt']}")


if __name__ == "__main__":
    demo_basic()
    demo_custom_epsilon()
