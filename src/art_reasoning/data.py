"""ART dataset name, text-field order, and split loading.

Taken from Project 1 (codewithlaurin/I.BA_NLP.H2601, commit 2dd80d9), keeping only what
Project 2 uses; the FastText preprocessing and vocabulary code were removed.
"""

from datasets import DatasetDict, load_dataset


DATASET_NAME = "amarfurt/art-nlp-hs26"
TEXT_FIELDS = ("observation_1", "observation_2", "hypothesis_1", "hypothesis_2")


def load_art_dataset(
    cache_dir: str | None = None, *, include_test: bool = True
) -> DatasetDict:
    """Request train/validation only unless the caller explicitly includes test."""
    names = ["train", "validation"] + (["test"] if include_test else [])
    splits = load_dataset(DATASET_NAME, cache_dir=cache_dir, split=names)
    return DatasetDict(dict(zip(names, splits, strict=True)))
