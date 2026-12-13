"""Input format, occlusion, padding, and candidate scoring of the Transformer pipeline.

The tokenizer is the one used in training (bert-base-cased at a fixed revision); it is downloaded
from the Hugging Face Hub on first use. The scorer tests use a tiny randomly initialized BERT.
"""

import unittest

import torch
from transformers import AutoTokenizer, BertConfig, BertModel

from src.art_reasoning.models.bert_candidate_scorer import BertCandidateScorer
from src.art_reasoning.transformer_data import (
    OCCLUSIONS, CandidateBatch, CandidateCollator, CandidateDataset,
)

EXAMPLE = {
    "observation_1": "Anna lost her keys.",
    "observation_2": "She got into her flat.",
    "hypothesis_1": "Her neighbour had a spare key.",
    "hypothesis_2": "She bought a new car.",
    "label": 1,
}
LONGER_EXAMPLE = {
    **EXAMPLE,
    "hypothesis_2": "She walked around the whole city for hours looking for a locksmith.",
    "label": 2,
}


def decode(tokenizer, candidate: dict) -> str:
    return tokenizer.decode(candidate["input_ids"])


class CandidateDatasetTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tokenizer = AutoTokenizer.from_pretrained(
            "google-bert/bert-base-cased", revision="cd5ef92a9fb2f889e972770a36d4ed042daf221e"
        )

    def test_full_input_pairs_observation_1_with_hypothesis_and_observation_2(self):
        candidates, label = CandidateDataset([EXAMPLE], self.tokenizer)[0]
        self.assertEqual(label, 0)  # labels are zero-based for cross-entropy
        self.assertEqual(
            decode(self.tokenizer, candidates[0]),
            "[CLS] Anna lost her keys. [SEP] Her neighbour had a spare key. She got into her flat. [SEP]",
        )
        self.assertEqual(
            decode(self.tokenizer, candidates[1]),
            "[CLS] Anna lost her keys. [SEP] She bought a new car. She got into her flat. [SEP]",
        )

    def test_segment_ids_separate_observation_1_from_the_rest(self):
        candidates, _ = CandidateDataset([EXAMPLE], self.tokenizer)[0]
        ids, segments = candidates[0]["input_ids"], candidates[0]["token_type_ids"]
        first_sep = ids.index(self.tokenizer.sep_token_id)
        self.assertEqual(set(segments[:first_sep + 1]), {0})
        self.assertEqual(set(segments[first_sep + 1:]), {1})

    def test_occluding_both_observations_leaves_the_hypothesis_only(self):
        candidates, _ = CandidateDataset([EXAMPLE], self.tokenizer, occluded=OCCLUSIONS["observations"])[0]
        self.assertEqual(decode(self.tokenizer, candidates[0]), "[CLS] [SEP] Her neighbour had a spare key. [SEP]")
        self.assertEqual(decode(self.tokenizer, candidates[1]), "[CLS] [SEP] She bought a new car. [SEP]")

    def test_occluding_one_observation_keeps_the_other(self):
        without_o1, _ = CandidateDataset([EXAMPLE], self.tokenizer, occluded=OCCLUSIONS["observation_1"])[0]
        self.assertEqual(
            decode(self.tokenizer, without_o1[0]),
            "[CLS] [SEP] Her neighbour had a spare key. She got into her flat. [SEP]",
        )
        without_o2, _ = CandidateDataset([EXAMPLE], self.tokenizer, occluded=OCCLUSIONS["observation_2"])[0]
        self.assertEqual(
            decode(self.tokenizer, without_o2[0]),
            "[CLS] Anna lost her keys. [SEP] Her neighbour had a spare key. [SEP]",
        )

    def test_only_observations_can_be_occluded(self):
        with self.assertRaises(ValueError):
            CandidateDataset([EXAMPLE], self.tokenizer, occluded=("hypothesis_1",))

    def test_inputs_are_never_truncated(self):
        with self.assertRaisesRegex(ValueError, "never truncated"):
            CandidateDataset([EXAMPLE], self.tokenizer, max_length=8)

    def test_invalid_labels_and_empty_text_are_rejected(self):
        with self.assertRaises(ValueError):
            CandidateDataset([{**EXAMPLE, "label": 0}], self.tokenizer)
        with self.assertRaises(ValueError):
            CandidateDataset([{**EXAMPLE, "hypothesis_2": "  "}], self.tokenizer)

    def test_collator_pads_dynamically_on_the_right_with_attention_mask(self):
        data = CandidateDataset([EXAMPLE, LONGER_EXAMPLE], self.tokenizer)
        batch = CandidateCollator(self.tokenizer)([data[0], data[1]])
        longest = max(len(c["input_ids"]) for choices, _ in data for c in choices)
        self.assertEqual(tuple(batch.inputs["input_ids"].shape), (2, 2, longest))
        self.assertEqual(batch.labels.tolist(), [0, 1])
        for example, (choices, _) in enumerate(data):
            for choice, candidate in enumerate(choices):
                length = len(candidate["input_ids"])
                mask = batch.inputs["attention_mask"][example, choice].tolist()
                self.assertEqual(mask, [1] * length + [0] * (longest - length))
                padding = batch.inputs["input_ids"][example, choice, length:].tolist()
                self.assertEqual(set(padding) or {self.tokenizer.pad_token_id}, {self.tokenizer.pad_token_id})


class BertCandidateScorerTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        config = BertConfig(vocab_size=50, hidden_size=16, num_hidden_layers=2, num_attention_heads=2,
                            intermediate_size=32, max_position_embeddings=32)
        self.model = BertCandidateScorer(BertModel(config, add_pooling_layer=False)).eval()

    @staticmethod
    def make_batch(candidate_ids: list[list[list[int]]]) -> CandidateBatch:
        """Right-pad token IDs (B, 2, variable length) with 0 and build the attention mask."""
        length = max(len(ids) for choices in candidate_ids for ids in choices)
        input_ids = [[ids + [0] * (length - len(ids)) for ids in choices] for choices in candidate_ids]
        mask = [[[1] * len(ids) + [0] * (length - len(ids)) for ids in choices] for choices in candidate_ids]
        return CandidateBatch(
            {"input_ids": torch.tensor(input_ids), "attention_mask": torch.tensor(mask)},
            torch.zeros(len(candidate_ids), dtype=torch.long),
        )

    def test_returns_one_logit_per_candidate(self):
        logits = self.model(self.make_batch([[[1, 5, 2], [1, 6, 7, 2]], [[1, 8, 2], [1, 9, 2]]]))
        self.assertEqual(tuple(logits.shape), (2, 2))

    def test_padding_does_not_change_the_scores(self):
        short = [[1, 5, 2], [1, 6, 2]]
        alone = self.model(self.make_batch([short]))
        with_longer = self.model(self.make_batch([short, [[1, 3, 4, 5, 6, 7, 2], [1, 8, 2]]]))
        torch.testing.assert_close(alone[0], with_longer[0])

    def test_each_candidate_is_scored_independently_of_the_other(self):
        first, second = [1, 5, 2], [1, 6, 7, 2]
        logits = self.model(self.make_batch([[first, second]]))
        swapped = self.model(self.make_batch([[second, first]]))
        torch.testing.assert_close(logits.flip(-1), swapped)


if __name__ == "__main__":
    unittest.main()
