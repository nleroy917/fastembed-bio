#!/usr/bin/env python3
"""
Compute CANONICAL_VECTOR_VALUES for a model's tests using the original HuggingFace model.

Canonical values pin the numerical output of a model in the test suite. They must come
from the *reference* PyTorch implementation, never from fastembed-bio itself -- otherwise
the test only asserts that the library still agrees with its own past output, including
any bug baked in during ONNX conversion.

This script reproduces the pipeline in `fastembed_bio/{protein,dna}/embedding.py`:
uppercase the sequence, mean-pool `last_hidden_state` weighted by the attention mask
(special tokens included, since their mask is 1), then L2-normalize.

Usage:
    python scripts/compute_canonical_values.py --model facebook/esm2_t6_8M_UR50D

    # verify the published ONNX model agrees with the reference
    python scripts/compute_canonical_values.py --model PoetschLab/GROVER \
        --sequence ATCGATCGATCG --trust-remote-code --compare dna

"""

import argparse

from typing import Sequence

import numpy as np
import torch

from transformers import AutoModel, AutoTokenizer


# first sequence in tests/test_protein_embeddings.py::SAMPLE_SEQUENCES
DEFAULT_PROTEIN_SEQUENCE = "MKTVRQERLKSIVRILERSKEPVSGAQLAEELSVSRQVIVQDIAYLRSLGYNIVATPRGYVLAGG"


def reference_embed(
    model_name: str,
    sequences: Sequence[str],
    trust_remote_code: bool = False,
) -> np.ndarray:
    """
    Embed sequences with the original HuggingFace model.

    Mirrors `onnx_embed` + `_post_process_onnx_output` in the fastembed-bio embedding
    classes. Sequences are embedded one at a time, matching the canonical-value test,
    which passes a single sequence and therefore never pads.

    Args:
        model_name: HuggingFace model identifier (e.g., facebook/esm2_t6_8M_UR50D)
        sequences: Sequences to embed
        trust_remote_code: Pass through to transformers, needed for models with custom code

    Returns:
        Array of shape (len(sequences), dim) of L2-normalized mean-pooled embeddings
    """
    print(f"Loading reference model: {model_name}")
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=trust_remote_code)
    model = AutoModel.from_pretrained(model_name, trust_remote_code=trust_remote_code)
    model.eval()

    embeddings: list[np.ndarray] = []
    for sequence in sequences:
        batch = tokenizer([sequence.upper()], return_tensors="pt")

        with torch.no_grad():
            hidden = model(**batch).last_hidden_state.numpy()

        mask = batch["attention_mask"].numpy()[..., None]
        pooled = (hidden * mask).sum(axis=1) / np.clip(mask.sum(axis=1), 1e-9, None)
        embeddings.append(pooled[0])

    stacked = np.stack(embeddings, axis=0)
    norms = np.linalg.norm(stacked, ord=2, axis=1, keepdims=True)
    return stacked / np.maximum(norms, 1e-12)


def format_snippet(model_name: str, embedding: np.ndarray, dims: int, decimals: int) -> str:
    """
    Format an embedding as a paste-ready CANONICAL_VECTOR_VALUES entry.

    Args:
        model_name: HuggingFace model identifier, used as the dict key
        embedding: The reference embedding for the canonical sequence
        dims: How many leading dimensions to pin
        decimals: Rounding applied to the pinned values

    Returns:
        Source snippet to paste into the test module
    """
    values = ", ".join(f"{v:.{decimals}f}" for v in embedding[:dims])
    return (
        "CANONICAL_VECTOR_VALUES = {\n"
        f'    "{model_name}": np.array(\n'
        f"        [{values}]\n"
        "    ),\n"
        "}"
    )


def compare_with_fastembed(
    modality: str,
    model_name: str,
    sequences: Sequence[str],
    reference: np.ndarray,
) -> None:
    """
    Embed the same sequences with fastembed-bio and report the difference.

    This is a verification step, not a source of canonical values: a large difference
    means the ONNX export or the tokenizer loader diverges from the reference.

    Args:
        modality: Which public embedding class to use ("protein" or "dna")
        model_name: Model to load in fastembed-bio
        sequences: The same sequences passed to the reference model
        reference: Embeddings returned by `reference_embed`
    """
    if modality == "protein":
        from fastembed_bio import ProteinEmbedding as Embedding
    elif modality == "dna":
        from fastembed_bio import DNAEmbedding as Embedding
    else:
        raise ValueError(f"Unknown modality: {modality}")

    print(f"\nEmbedding with fastembed-bio ({modality})...")
    actual = np.stack(list(Embedding(model_name).embed(list(sequences))), axis=0)

    if actual.shape != reference.shape:
        print(f"✗ Shape mismatch: reference {reference.shape}, fastembed-bio {actual.shape}")
        return

    max_diff = np.abs(actual - reference).max()
    print(f"Max diff: {max_diff:.2e}")
    # the canonical test compares against the reference with atol=1e-3
    print("✓ Match!" if max_diff < 1e-3 else "✗ Mismatch -- check the ONNX export")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compute canonical test vectors from the original HuggingFace model"
    )
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        help="HuggingFace model identifier of the ORIGINAL model, not the ONNX repo",
    )
    parser.add_argument(
        "--sequence",
        type=str,
        action="append",
        dest="sequences",
        help=(
            "Sequence to embed, repeatable. Must match the sequence the test embeds "
            f"(default: the first protein sample sequence, {DEFAULT_PROTEIN_SEQUENCE[:16]}...)"
        ),
    )
    parser.add_argument(
        "--dims",
        type=int,
        default=5,
        help="Number of leading dimensions to pin (default: 5)",
    )
    parser.add_argument(
        "--decimals",
        type=int,
        default=4,
        help="Decimal places to round the pinned values to (default: 4)",
    )
    parser.add_argument(
        "--trust-remote-code",
        action="store_true",
        help="Needed for models with custom modeling code, e.g. GROVER",
    )
    parser.add_argument(
        "--compare",
        type=str,
        choices=["protein", "dna"],
        help="Also embed with fastembed-bio and report the max difference",
    )

    args = parser.parse_args()
    sequences = args.sequences or [DEFAULT_PROTEIN_SEQUENCE]

    reference = reference_embed(args.model, sequences, trust_remote_code=args.trust_remote_code)
    print(f"Reference embeddings: {reference.shape}")

    print("\nPaste into the test module:\n")
    print(format_snippet(args.model, reference[0], args.dims, args.decimals))

    if args.compare:
        compare_with_fastembed(args.compare, args.model, sequences, reference)


if __name__ == "__main__":
    main()
