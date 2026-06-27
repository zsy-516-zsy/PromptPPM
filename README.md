# PromptPPM

**Prompt Privacy Protection Method Using Differential Privacy for Large Language Models**

A framework for identifying, sanitizing, and restoring privacy entities in LLM prompts, achieving a better balance between privacy protection and utility.

## Architecture

The pipeline consists of three core modules:

```
User Prompt
    |
    v
+-------------------------------------------+
| 1. Privacy Entity Recognition             |
|    - GoT-based instruction tuning data    |
|    - IRAG (Iterative RAG)                 |
|    - Topic-consistency retrieval          |
+-------------------+-----------------------+
                    | recognized entities
                    v
+-------------------------------------------+
| 2. Privacy Entity Sanitization            |
|    - MLM candidate generation             |
|    - Hybrid scoring function              |
|    - Exponential mechanism (DP)           |
+-------------------+-----------------------+
                    | sanitized prompt
                    v
          +-------------------+
          |   LLM (API/Local)  |
          +---------+---------+
                    | sanitized response
                    v
+-------------------------------------------+
| 3. Response Restoration                   |
|    - Context-aware response repair        |
|    - Privacy-preserving rewriting         |
+-------------------+-----------------------+
                    | restored output
                    v
             Final Response
```

## Quick Start

### Installation

```bash
pip install -r requirements.txt
# For embedding support (recognition module):
pip install angle-emb pyyaml
```

### Basic Usage

```python
from promptppm import PromptPPM

# Initialize pipeline
ppm = PromptPPM()

# Load fine-tuning data (required for entity recognition)
ppm.load_recognition_data("path/to/fine_tune_data.json")

# Run the full pipeline
result = ppm.run(
    prompt="My name is Alice Johnson and my email is alice@example.com.",
    epsilon=1.0,
)

print(f"Entities found: {result['entities']}")
print(f"Sanitized: {result['sanitized_prompt']}")
print(f"Replacements: {result['replacements']}")
```

### Command Line

```bash
# With inline prompt
python main.py --prompt "My name is Alice, phone is 123-4567."

# With config file
python main.py --config config.yaml --prompt-file prompt.txt

# Custom privacy budget
python main.py --prompt "..." --epsilon 0.5

# Save output
python main.py --prompt "..." --output results.json

# Enable response restoration (requires LLM response)
python main.py --prompt "..." --restore
```

## Module Overview

### `promptppm/recognition/` - Privacy Entity Recognition

Uses RAG (Retrieval-Augmented Generation) with topic-consistency aware retrieval and optional iterative refinement (IRAG) to identify privacy entities in prompts.

Key classes:
- `PrivacyEntityRecognizer` - Main recognizer with single-pass and iterative modes
- `EmbeddingRetriever` - Embedding-based retrieval with topic filtering
- `OllamaClient` - Lightweight client for local LLM inference

### `promptppm/sanitization/` - Privacy Entity Sanitization

Implements differentially private entity replacement using:
- MLM (BERT) for candidate generation with contextual concatenation
- Hybrid scoring function (probability, similarity, perplexity)
- Exponential mechanism for differentially private selection

Key classes:
- `PrivacySanitizer` - Main sanitizer that processes entities sequentially

### `promptppm/restoration/` - Response Restoration

Restores LLM response quality after sanitization using context-aware LLM prompting, ensuring alignment with original prompt intent without leaking private information.

Key classes:
- `ResponseRestorer` - Restores sanitized responses

## Configuration

See `config.yaml` for all available options. Key parameters:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `model.recognition_model` | `{recognition_model}` | LLM for entity recognition |
| `sanitization.epsilon` | `1.0` | Privacy budget (lower = stronger) |
| `sanitization.weight_prob` | `1.0` | MLM probability weight |
| `sanitization.weight_privacy` | `0.0` | Privacy-similarity weight |
| `sanitization.weight_perplexity` | `0.0` | Perplexity weight |
| `retrieval.top_n` | `2` | Number of similar examples |

## Project Structure

```
PromptPPM/
|-- main.py                       Pipeline entry point
|-- config.yaml                   Configuration template
|-- setup.py                      Package setup
|-- requirements.txt              Dependencies
|-- README.md                     This file
|-- promptppm/                    Main package
|   |-- pipeline.py               Pipeline orchestrator
|   |-- recognition/              Module 1: Entity recognition
|   |-- sanitization/             Module 2: Entity sanitization
|   |-- restoration/              Module 3: Response restoration

|-- examples/                     Usage examples
```

## Code Availability

The source code is publicly available at:
**https://github.com/zsy-516-zsy/PromptPPM**

The source code is publicly available at:
**https://github.com/zsy-516-zsy/PromptPPM**
## Citation

If you use PromptPPM in your research, please cite:

```
@article{promptppm2025,
  title={PromptPPM: Prompt Privacy Protection Method Using Differential Privacy for Large Language Models},
  year={2025}
}
```

## License

MIT

