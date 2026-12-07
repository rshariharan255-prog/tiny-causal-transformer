# tiny-causal-transformer
PyTorch character-level decoder Transformer built from scratch with manual causal self-attention, text generation, and attention maps.
# Character-Level Transformer Language Model

A clean, self-contained PyTorch implementation of a decoder-only, character-level Transformer language model (`TransformerLM`) built from scratch with manual causal scaled dot-product self-attention, training diagnostics, and attention visualization.

## Overview

The project is contained in [`transformer.ipynb`](transformer.ipynb) and walks step-by-step through building, training, evaluating, and inspecting an autoregressive Transformer language model:

1. **Environment & Seed Setup** — Configures PyTorch (`torch.manual_seed(42)`) with automatic `cuda` / `cpu` selection.
2. **Hyperparameter Configuration** — Defines model dimensions and training schedule.
3. **Dataset Loading** — Downloads Jane Austen's *Pride and Prejudice* from Project Gutenberg (`pg1342.txt`) into `input.txt`, with a built-in fallback passage when offline.
4. **Character Encoding & Splits** — Builds a character-level vocabulary (`stoi` / `itos`) and a 90% / 10% train/validation split.
5. **Transformer Architecture** — Implements causal `SelfAttentionHead`, `MultiHeadAttention`, `FeedForward`, pre-norm residual `Block`s, and `TransformerLM` from scratch using `torch.nn`.
6. **Training Loop** — Optimizes with `AdamW`, gradient norm clipping (`1.0`), and periodic train/validation loss estimation.
7. **Loss & Perplexity Visualization** — Plots training vs. validation cross-entropy curves and computes validation perplexity.
8. **Validation Accuracy** — Evaluates next-token (top-1) prediction accuracy across validation batches.
9. **Next-Character Probability Inspector** — Inspects top-k next-character probabilities for custom prompts via `top_next_tokens()`.
10. **Autoregressive Text Generation** — Generates text with temperature scaling and top-k filtering via `generate_text()`.
11. **Attention Pattern Visualization** — Plots causal self-attention heatmaps (`Layer 1, head 1` and `Layer 4, head 1`) over validation tokens.
12. **Model Export** — Saves the trained `state_dict` to `transformer_lm.pt`.

## Model & Training Configuration

| Parameter | Value | Description |
| --- | --- | --- |
| `batch_size` | `64` | Sequences per training batch |
| `block_size` | `128` | Maximum context window (characters) |
| `n_embd` | `128` | Token & positional embedding dimension |
| `n_head` | `4` | Self-attention heads per Transformer block |
| `n_layer` | `4` | Number of stacked Transformer blocks |
| `dropout` | `0.1` | Dropout probability |
| `learning_rate` | `3e-4` | AdamW learning rate |
| `max_iters` | `3000` | Total training iterations |
| `eval_interval` | `250` | Steps between validation evaluations |
| `eval_iters` | `100` | Batches averaged per loss estimate |

## Repository Structure

```text
transformer-lm/
├── transformer.ipynb   # End-to-end Transformer LM notebook
├── requirements.txt    # Python package dependencies
├── .gitignore          # Ignored caches, datasets, and weights
└── README.md           # Project documentation
```

## Getting Started

### Prerequisites

- Python 3.9+
- PyTorch (CUDA-enabled GPU recommended for faster training, though CPU also works)

### Installation

```bash
pip install -r requirements.txt
```

### Running the Notebook

Open and run the notebook locally with Jupyter:

```bash
jupyter notebook transformer.ipynb
```

Or upload `transformer.ipynb` to Google Colab (a T4 GPU runtime is configured in the notebook metadata). Running all cells sequentially will download the corpus, train the model, display training curves and attention heatmaps, generate sample text, and export weights to `transformer_lm.pt`.
