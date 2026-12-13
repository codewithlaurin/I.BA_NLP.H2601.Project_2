"""Prompt construction, answer parsing, and order averaging of the prompted LLM. No API calls."""

import math
import unittest

from combine_llm_orders import average_prediction, combine
from evaluate_llm import answer_probabilities, swap_hypotheses
from src.art_reasoning.llm_prompts import (
    PERSONAS, SYSTEM_PROMPT, THINKING_END, build_messages, choose_demonstrations, format_example,
    parse_answer,
)

EXAMPLE = {
    "observation_1": "Anna lost her keys.",
    "observation_2": "She got into her flat.",
    "hypothesis_1": "Her neighbour had a spare key.",
    "hypothesis_2": "She bought a new car.",
    "label": 1,
}


class ParseAnswerTest(unittest.TestCase):
    def test_accepts_only_a_bare_digit(self):
        for reply, expected in [("1", 1), ("2", 2), (" 2. ", 2), ("1\n", 1)]:
            self.assertEqual(parse_answer(reply), expected, reply)

    def test_everything_else_is_invalid(self):
        for reply in ["Hypothesis 1", "12", "1 because", "", None, "3", "**2**"]:
            self.assertIsNone(parse_answer(reply), reply)

    def test_thinking_reply_uses_the_answer_line_after_the_reasoning(self):
        reply = f"Maybe 1? No.{THINKING_END}\nThe neighbour explains it.\nAnswer: 1"
        self.assertEqual(parse_answer(reply, thinking=True), 1)

    def test_thinking_reply_without_answer_line_is_invalid(self):
        self.assertIsNone(parse_answer("I think the answer is", thinking=True))
        self.assertIsNone(parse_answer(f"...{THINKING_END}\n**Answer: 2**", thinking=True))


class PromptTest(unittest.TestCase):
    def test_demonstrations_are_balanced_reproducible_and_shuffled(self):
        train = [{"label": 1 + i % 2} for i in range(100)]
        chosen = choose_demonstrations(train, shots=8, seed=42)
        self.assertEqual(chosen, choose_demonstrations(train, shots=8, seed=42))
        self.assertEqual(len(set(chosen)), 8)
        self.assertEqual(sorted(train[i]["label"] for i in chosen), [1, 1, 1, 1, 2, 2, 2, 2])
        self.assertNotEqual([train[i]["label"] for i in chosen], [1, 1, 1, 1, 2, 2, 2, 2])
        with self.assertRaises(ValueError):
            choose_demonstrations(train, shots=3, seed=42)

    def test_few_shot_messages_alternate_demonstrations_and_gold_answers(self):
        demonstration = {**EXAMPLE, "label": 2}
        messages = build_messages(EXAMPLE, [demonstration])
        self.assertEqual([m["role"] for m in messages], ["system", "user", "assistant", "user"])
        self.assertEqual(messages[0]["content"], SYSTEM_PROMPT)
        self.assertEqual(messages[2]["content"], "2")
        self.assertEqual(messages[3]["content"], format_example(EXAMPLE))

    def test_example_text_is_raw_and_complete(self):
        text = format_example(EXAMPLE)
        for field in ("observation_1", "observation_2", "hypothesis_1", "hypothesis_2"):
            self.assertIn(EXAMPLE[field], text)

    def test_thinking_model_gets_no_demonstrations(self):
        self.assertEqual([m["role"] for m in build_messages(EXAMPLE, thinking=True)], ["user"])
        with self.assertRaises(ValueError):
            build_messages(EXAMPLE, [EXAMPLE], thinking=True)

    def test_persona_sentence_goes_before_the_unchanged_system_prompt(self):
        messages = build_messages(EXAMPLE, [EXAMPLE], persona="logic_expert")
        self.assertEqual(messages[0]["content"], "You are a logic expert. " + SYSTEM_PROMPT)
        self.assertEqual(messages[1:], build_messages(EXAMPLE, [EXAMPLE])[1:])
        self.assertTrue(all(sentence.endswith(".") for sentence in PERSONAS.values()))

    def test_thinking_model_gets_no_persona(self):
        with self.assertRaises(ValueError):
            build_messages(EXAMPLE, thinking=True, persona="logic_expert")


class AnswerProbabilitiesTest(unittest.TestCase):
    def test_normalizes_over_the_two_digits(self):
        alternatives = [{"token": "1", "logprob": math.log(0.6)}, {"token": "2", "logprob": math.log(0.2)},
                        {"token": "The", "logprob": math.log(0.1)}]
        probabilities = answer_probabilities(alternatives, swapped=False)
        self.assertAlmostEqual(probabilities[0], 0.75)
        self.assertAlmostEqual(probabilities[1], 0.25)

    def test_swapped_run_is_mapped_back_to_dataset_order(self):
        alternatives = [{"token": "1", "logprob": math.log(0.6)}, {"token": "2", "logprob": math.log(0.2)}]
        probabilities = answer_probabilities(alternatives, swapped=True)
        self.assertAlmostEqual(probabilities[0], 0.25)
        self.assertAlmostEqual(probabilities[1], 0.75)

    def test_first_occurrence_of_a_digit_counts_and_missing_digits_give_none(self):
        alternatives = [{"token": "2", "logprob": math.log(0.5)}, {"token": " 2", "logprob": math.log(0.4)}]
        self.assertEqual(answer_probabilities(alternatives, swapped=False), [0.0, 1.0])
        self.assertIsNone(answer_probabilities([{"token": "The", "logprob": -0.1}], swapped=False))
        self.assertIsNone(answer_probabilities(None, swapped=False))

    def test_swap_hypotheses_exchanges_only_the_hypotheses(self):
        swapped = swap_hypotheses(EXAMPLE)
        self.assertEqual(swapped["hypothesis_1"], EXAMPLE["hypothesis_2"])
        self.assertEqual(swapped["hypothesis_2"], EXAMPLE["hypothesis_1"])
        self.assertEqual(swapped["label"], EXAMPLE["label"])  # labels stay in dataset order


class OrderAveragingTest(unittest.TestCase):
    def test_averages_both_orders(self):
        predicted, averaged = average_prediction([0.75, 0.25], [0.5, 0.5])
        self.assertEqual(predicted, 1)
        self.assertEqual(averaged, [0.625, 0.375])

    def test_one_order_decides_alone_if_the_other_has_no_digits(self):
        self.assertEqual(average_prediction(None, [0.3, 0.7]), (2, [0.3, 0.7]))

    def test_no_probabilities_or_an_exact_tie_is_invalid(self):
        self.assertEqual(average_prediction(None, None), (None, None))
        self.assertEqual(average_prediction([0.75, 0.25], [0.25, 0.75]), (None, [0.5, 0.5]))

    def test_combine_rejects_runs_with_different_examples(self):
        def reply(example, probabilities):
            return {"example_index": 0, **example, "probabilities": probabilities, "predicted_label": 1,
                    "usage": {"prompt_tokens": 10, "completion_tokens": 1, "total_tokens": 11},
                    "raw_response": "1", "finish_reason": "stop", "served_model": "test"}

        combined = combine([reply(EXAMPLE, [0.4, 0.6])], [reply(EXAMPLE, [0.8, 0.2])])
        self.assertEqual(combined[0]["predicted_label"], 1)
        self.assertTrue(combined[0]["correct"])
        self.assertEqual(combined[0]["usage"]["prompt_tokens"], 20)
        with self.assertRaises(SystemExit):
            combine([reply(EXAMPLE, [0.4, 0.6])], [reply({**EXAMPLE, "hypothesis_1": "Other."}, [0.8, 0.2])])


if __name__ == "__main__":
    unittest.main()
