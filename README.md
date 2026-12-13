# I.BA_NLP.H2601.Project_2

Project 2 of the HSLU NLP course (HS26): a randomly initialized BERT, a pretrained BERT, and a prompted LLM on the ART dataset.

**Author:** Laurin Lötscher, Lucerne University of Applied Sciences and Arts (HSLU), course NLP (I.BA_NLP.H2601), autumn semester 2026. **License:** [MIT](LICENSE).

This repository is a cleaned-up version of the course repository [codewithlaurin/I.BA_NLP.H2601](https://github.com/codewithlaurin/I.BA_NLP.H2601), made for this project. It contains only the Project 2 code. Project 1 and the full development history remain in the course repository. The helpers in `src/art_reasoning/` (data loading, batching, training loop, W&B tracking) were taken from it at commit [2dd80d9](https://github.com/codewithlaurin/I.BA_NLP.H2601/tree/2dd80d99359a2cfb6021f77dda6b663a22b63a4b) and reduced to what Project 2 uses. The later Project 2 changes in the course repository, up to commit [de36ac6](https://github.com/codewithlaurin/I.BA_NLP.H2601/commit/de36ac6) (hypothesis-only model), were ported here.

The expectations recorded before the project are in [EXPECTATIONS.md](EXPECTATIONS.md).

## Setup

Requirements: Python 3.14 and [uv](https://docs.astral.sh/uv/).

```sh
uv sync --locked
uv run wandb login                          # only for W&B logging; otherwise pass --wandb-mode disabled
echo "CSCS_INFERENCE_API_KEY=<key>" > .env  # only for the LLM scripts; .env is git-ignored
uv run python -m unittest                   # 27 tests; downloads the bert-base-cased tokenizer on first run
```

| Script | Purpose |
| --- | --- |
| `train_transformer.py` | Train one Transformer (random init or pretrained); `--occlude observations` trains on hypotheses only |
| `evaluate_transformer.py` | Evaluate a saved checkpoint on one split, optionally with observations removed |
| `evaluate_llm.py` | Prompt Apertus through the CSCS API on one split |
| `combine_llm_orders.py` | Average a dataset-order and a swapped-order LLM run |
| `analyze_errors.py` | Compare the saved predictions of several models |
| `upload_checkpoints.py` | Attach finished checkpoints to their W&B runs as model artifacts |

A single run also works locally, for example the final pretrained configuration:

```sh
uv run python train_transformer.py --initialization pretrained --scheduler linear \
    --learning-rate 1e-5 --epochs 20 --patience 20 --seed 42 --batch-size 128 --wandb-mode disabled
```

Each run writes `best.pt`, `config.json`, `summary.json`, the tokenizer and the encoder configuration to `outputs/project2/<run>/`, and checks after training that the restored checkpoint reproduces its validation metrics.

## Final Transformer checkpoints

Both models are `bert-base-cased` with the same scoring head: one pretrained, one with all weights randomly initialized. Hyperparameters were selected on validation only, using the W&B sweeps in [`docs/project2/`](docs/project2/), all with seed 42, batch size 128, and the checkpoint of the epoch with the best validation accuracy:

1. learning rate {`1e-6`, `1e-5`, `1e-4`, `1e-3`} × schedule {`linear`, `onecycle`};
2. dropout 0.3 against BERT's 0.1;
3. a 20-epoch budget against 10 epochs.

The final checkpoint per model is the run with the highest validation accuracy across these stages.

| Model | Configuration | W&B checkpoint | Best epoch | Train | Validation | Test |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| Pretrained | `linear`, lr `1e-5`, dropout 0.1, 20 epochs | `model-p97qvvsp:v0` | 8 | 0.990 | 0.854 | **0.576** |
| Random init | `onecycle`, lr `1e-5`, dropout 0.1, 20 epochs | `model-bem4leih:v0` | 11 | 0.801 | 0.668 | **0.535** |

Test confusion matrices (rows: gold hypothesis 1/2; columns: predicted 1/2):

| Pretrained | Random init |
| --- | --- |
| 422 · 359 / 290 · 461 | 415 · 366 / 346 · 405 |

Observations, single seed, evaluated on 2026-12-08:
- **Pretrained model:** 27.8 points lower on test than on validation; its test loss (1.88) is almost four times its validation loss (0.51).
- **Random-init model:** 13.3 points lower, 3.5 points above chance.
- **Pretraining advantage:** 4.1 points on test against 18.6 on validation (exact McNemar test, p = 0.010 on test).
- **Earlier runs:** the Project 1 GRU showed a similar gap (67.0% validation, 53.7% test).
- **Test exposure:** before this evaluation, the test split had been seen in Project 1 and by one setup check on 2026-11-15; neither was used for a decision.

No input is truncated. The longest candidate sequence is 66 tokens including special tokens, far below the 512-token limit.

### Reproduce the evaluation

The checkpoints are W&B artifacts. Each holds `best.pt`, the run configuration, the tokenizer, and the encoder configuration, and downloading them requires access to the W&B project. Training doesn't upload checkpoints. The 14 checkpoints within 1.3 points of each model's best were attached to their W&B runs afterwards, on 2026-12-08, and the hypothesis-only checkpoint on 2026-12-12. Both uploads used the same procedure as `upload_checkpoints.py`. The other checkpoints exist only in the run folders.

```sh
uv run wandb artifact get laurin-uni-workspace/nlp-transformers/model-p97qvvsp:v0 --root outputs/project2/p97qvvsp
uv run python evaluate_transformer.py outputs/project2/p97qvvsp/best.pt --split test
```

Use `model-bem4leih:v0` for the random-init model. The script writes `<split>_metrics.json` and `<split>_predictions.jsonl` next to the checkpoint. The reported values were computed on an Apple GPU (MPS, batch size 16). Validation reproduced the values logged during training exactly.

## Prompted LLM

`swiss-ai/Apertus-v1.5-70B` (non-thinking) through the CSCS Inference API, temperature 0. Prompts were compared on validation only: zero-shot 0.890, few-shot 4 0.913, few-shot 8 0.918. The thinking model (`-thinking`, zero-shot) reached 0.916 with 30 invalid replies and was not evaluated on test. Few-shot demonstrations come from the train split.

**Frozen setting: few-shot 8, averaged over both hypothesis orders.** Each example is asked twice, once with the hypotheses in dataset order and once swapped. The probabilities of the answer digits (top-5 log probabilities of the first output token, normalized over "1" and "2") are averaged per hypothesis, and the higher average is predicted. If only one order gives digit probabilities, that order decides alone. An example counts as invalid, and therefore wrong, only if neither order gives digit probabilities or the averages are exactly tied. This was decided on 2026-12-10 after a validation analysis, before any LLM test evaluation:
- **Order dependence:** in dataset order, 9.1% of the validation answers changed when only the hypothesis order was swapped. In almost all of these, the model chose the same position both times.
- **Symmetry:** averaging makes the LLM order-symmetric, like the Transformers, which score each hypothesis separately.
- **Validation result:** 0.940 against 0.918 in dataset order (36 vs 14 discordant examples, McNemar p = 0.003). The setting was chosen after seeing these results, so 0.940 is optimistic.

| Approach | Validation | Test | Invalid on test |
| --- | ---: | ---: | ---: |
| **LLM, few-shot 8, order-averaged** | 0.940 | **0.811** | 0 |
| LLM, few-shot 8, dataset order (planned before the amendment) | 0.918 | 0.794 | 2 |
| Pretrained Transformer | 0.854 | 0.576 | – |
| Random-init Transformer | 0.668 | 0.535 | – |

Test confusion matrix of the order-averaged LLM (rows: gold hypothesis 1/2; columns: predicted 1/2): 635 · 146 / 143 · 608. The test run used 2.46M input and 6,184 output tokens.

Limits:
- **One run per setting.**
- **No pinned model revision:** the API doesn't pin one, and two identical validation runs differed on 9 of 1,000 predictions.
- **Possible ART exposure:** Apertus may have seen ART during pretraining; this can't be ruled out.

## Reproduce the results

The LLM runs need `CSCS_INFERENCE_API_KEY` in the environment or in a git-ignored `.env`. The Transformer evaluations need the checkpoints from [Reproduce the evaluation](#reproduce-the-evaluation).

```sh
# Transformer predictions per split, and the occlusion variants (also observation_1, observation_2)
uv run python evaluate_transformer.py outputs/project2/p97qvvsp/best.pt --split test
uv run python evaluate_transformer.py outputs/project2/p97qvvsp/best.pt --split test --occlude observations

# LLM: both hypothesis orders with answer probabilities, then the order-averaged run
uv run python evaluate_llm.py --prompt few_shot --shots 8 --answer-logprobs 5 --split test
uv run python evaluate_llm.py --prompt few_shot --shots 8 --answer-logprobs 5 --swap-hypotheses --split test
uv run python combine_llm_orders.py outputs/project2/llm/<dataset-order run> outputs/project2/llm/<swapped run>

# Thinking model (validation only)
uv run python evaluate_llm.py --model swiss-ai/Apertus-v1.5-70B-thinking

# Hypothesis-only model:
# the evaluation uses the training input (hypotheses only) automatically
uv run wandb artifact get laurin-uni-workspace/nlp-transformers/model-z3d4y2o4:v0 --root outputs/project2/z3d4y2o4
uv run python evaluate_transformer.py outputs/project2/z3d4y2o4/best.pt --split test

# Comparison report for one split, written to outputs/project2/error-analysis/
uv run python analyze_errors.py llm=outputs/project2/llm/<order-averaged run>/responses.jsonl \
    pretrained=outputs/project2/p97qvvsp/test_predictions.jsonl \
    random=outputs/project2/bem4leih/test_predictions.jsonl
```

Use `--split validation` or `--split train` for the other splits. `analyze_errors.py` detects the split from the number of examples.

## Tools, AI use and reused work

- **Coding agent:** Claude Code (Anthropic) was used throughout the project. It was used to:
  - write and refactor code: training, evaluation, LLM scripts, error analysis, tests;
  - run smoke checks and the analyses on the saved predictions;
  - draft documentation, including this README;
  - look up and check the cited literature.

  The experiment design, model and prompt selection, and the frozen settings were decided by the author. The author reviewed the generated code and ran the experiments.
- **Models:** [`google-bert/bert-base-cased`](https://huggingface.co/google-bert/bert-base-cased) (Devlin et al., 2019), pinned to revision `cd5ef92`. [`swiss-ai/Apertus-v1.5-70B`](https://huggingface.co/swiss-ai) (Swiss AI Initiative), accessed through the [CSCS Inference API](https://docs.cscs.ch/services/inference/).
- **Data:** the course dataset [`amarfurt/art-nlp-hs26`](https://huggingface.co/datasets/amarfurt/art-nlp-hs26), based on ART (Bhagavatula et al., *Abductive Commonsense Reasoning*, ICLR 2020).
- **Libraries:** PyTorch, Hugging Face Transformers and Datasets, Weights & Biases, uv.
- **Reused code:** the Project 1 helpers named above.
