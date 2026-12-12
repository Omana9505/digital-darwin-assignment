# Section B – Job-post Normalisation with LoRA

Fine-tunes a small language model (**Qwen3-1.7B**) using LoRA and FP16 on a free Google Colab NVIDIA T4 GPU to convert Indian job descriptions (English and Hinglish, with salaries in LPA) into structured JSON.

The output contains six fields: `role_category`, `work_mode`, `company`, `location`, `min_experience_years`, and `salary_lpa_max`. Fields not present in the job post are represented as `null`.

- Hugging Face model (LoRA adapter): https://huggingface.co/o-arya/jobpost-qwen3-lora
- Loss curve: `outputs/lora/loss_curve.png`

## Files

| File | Purpose |
|---|---|
| `make_data.py` | Generates the synthetic dataset into `data/` |
| `common.py` | Schema, prompt, JSON parsing and metrics shared by scripts |
| `train.py` | LoRA fine-tuning, loss curve generation and optional Hugging Face upload |
| `predict.py` | Generates predictions from a local model or Hugging Face repository |
| `evaluate.py` | Evaluates predictions and prints comparison metrics and incorrect examples |
| `make_hard.py` | Generates 30 manually written, differently worded test posts |
| `scratch.py` | Implements Rotary Position Embedding from scratch |
| `test_scratch.py` | Tests the RoPE implementation |
| `answers.md` | Answers to assignment questions Q1–Q4 with calculations |

## Installation

Python 3.11 is the required environment.

Install dependencies using:

```bash
python -m pip install -r requirements.txt
```

A GPU is recommended for training and faster inference. The prediction script also supports CPU inference, although it will be slower.

Training was performed on a free Google Colab NVIDIA T4 GPU using FP16 mixed precision.

## Dataset Generation

The dataset was generated synthetically using `make_data.py`.

1. **Labels first:** The generator randomly selects the job role (8 categories, with 4–8 job titles per category), work mode, fictional company name, city, minimum experience and salary.

2. **Text generation:** Template sentences in English and Hinglish (approximately 40% Hinglish) convert the selected facts into job descriptions. Additional information and distractor numbers, such as team size, notice period, founding year, interview rounds and referral bonuses, are included to prevent simple number copying. Some descriptions use bullet formatting.

3. **Missing values:** Fields are deliberately omitted in some examples. Work mode is missing in approximately 12%, company in 8%, experience in 12%, salary in 17% and location in 20%. Missing fields are labelled `null`.

4. **Labelling conventions:**
   - Fresher → 0 years
   - 6 months → 0.5 years
   - 3–5 years → minimum experience of 3 years
   - 8–12 LPA → maximum salary of 12 LPA

5. **Automatic validation:** Generated posts are checked for 80–200 words, valid labels, consistency between text and labels, and duplicate descriptions.

6. **Dataset split:** 1,500 training examples, 200 validation examples and 200 test examples, giving 1,900 unique posts. Random seed: 42.

7. **Manual verification:** `data/review_sample.csv` contains 100 randomly selected training examples for manual verification of all six output fields. The verification results are recorded in this CSV.

## Model Evaluation Methodology

The base and fine-tuned models were evaluated using the same prompt, test dataset, greedy decoding (`do_sample=False`) and evaluation metrics.

Commands:

```bash
python predict.py --model-dir Qwen/Qwen3-1.7B --input data/test.jsonl --output preds_base.jsonl

python predict.py --model-dir o-arya/jobpost-qwen3-lora --input data/test.jsonl --output preds_ft.jsonl

python evaluate.py --gold data/test.jsonl --preds base=preds_base.jsonl --preds finetuned=preds_ft.jsonl --show-errors finetuned=5
```

Metrics:

- **Valid JSON (%):** Percentage of predictions that parse as valid JSON objects.
- **Field F1:** Micro-F1 over non-null field values. Correct values count as true positives, incorrect values as false positives, and missed or incorrect gold values as false negatives.
- **Exact match (%):** Percentage of predictions where all six fields match the expected output, including null values.

String values are compared case-insensitively and numeric values are compared exactly.

## Training Configuration

Training command:

```bash
python make_data.py

python train.py --model Qwen/Qwen3-1.7B --out outputs/lora --batch-size 2 --grad-accum 8 --hub-repo o-arya/jobpost-qwen3-lora
```

Configuration:

- Base model: Qwen3-1.7B
- Fine-tuning method: LoRA
- Rank: 16
- Alpha: 32
- Dropout: 0.05
- Target modules: q, k, v, o, gate, up and down projections
- Learning rate: 2e-4 with cosine scheduling
- Epochs: 3
- Per-device batch size: 2
- Gradient accumulation: 8
- Effective batch size: 16
- Precision: FP16
- Loss calculation: Answer tokens only

An initial training attempt encountered GPU memory limitations. The final configuration used a per-step batch size of 2 with gradient accumulation of 8.

The recorded training run completed 282 steps in approximately 25 minutes on a Colab T4 GPU. The final recorded validation loss was approximately 2.0e-5.

The fine-tuned LoRA adapter was uploaded to Hugging Face:

https://huggingface.co/o-arya/jobpost-qwen3-lora

The repository contains the adapter and its configuration, while the base model is loaded separately.

## Results: Standard Test Set

The following results were reproduced using the saved base and fine-tuned predictions on 200 test posts.

| Model | Valid JSON (%) | Field F1 | Exact Match (%) |
|---|---:|---:|---:|
| Qwen3-1.7B (Base) | 100.0 | 74.41 | 7.5 |
| Qwen3-1.7B + LoRA | 100.0 | 100.0 | 100.0 |

Per-field accuracy:

| Field | Base (%) | Fine-tuned (%) |
|---|---:|---:|
| role_category | 21.5 | 100.0 |
| work_mode | 86.5 | 100.0 |
| company | 89.0 | 100.0 |
| location | 78.5 | 100.0 |
| min_experience_years | 80.0 | 100.0 |
| salary_lpa_max | 70.5 | 100.0 |

## Additional Generalisation Test

The standard test set was generated using the same template generator as the training data. Therefore, the 100% exact-match result does not establish equivalent performance on unseen real-world job descriptions.

To examine generalisation, an additional set of 30 manually written job posts with different wording was created using `make_hard.py`.

These posts contain approximately 23–82 words, making them shorter than the assignment's specified 80–200-word main dataset. This set is an additional stress test rather than a replacement for the standard test set.

| Model | Valid JSON (%) | Field F1 | Exact Match (%) |
|---|---:|---:|---:|
| Qwen3-1.7B (Base) | 100.0 | 82.8 | 13.33 |
| Qwen3-1.7B + LoRA | 100.0 | 99.1 | 93.33 |

The fine-tuned model achieved 93.33% exact match on the additional test set, with two incorrect examples out of 30.

## Error Analysis

Five incorrect examples are discussed below. The fine-tuned model produced two errors on the additional test set; the remaining three examples are errors from the base model.

1. **hard-08 (Fine-tuned): Experience conversion.** The phrase "Minimum 18 months of experience" was expected to produce `min_experience_years = 1.5`, but the model predicted `0.5`. The training data included six-month examples but did not adequately cover other month durations.

2. **hard-30 (Fine-tuned): Location extraction.** The phrase "Gujarat ke andar kaam" produced `"Gujarat"` instead of `null`. The expected schema requires a city, whereas Gujarat is a state. This also highlights the importance of clearly defining location-label conventions.

3. **hard-03 (Base): Location extraction.** The phrase "work from anywhere in India" resulted in `"India"` instead of `null`. The base model interpreted a country as a city.

4. **hard-05 (Base): Multiple field errors.** An SEO Executive job post produced `role_category = software_engineering`, `company = "D2C skincare brand"` and `salary_lpa_max = 0`, whereas the expected values were `marketing`, `null` and `null`.

5. **hard-09 (Base): Role classification.** The phrase "BDM – SaaS Sales" was classified as `software_engineering` instead of `sales`, likely because the model associated the term SaaS with software engineering. Fine-tuning corrected this classification in the additional test.

## Hugging Face Verification

The fine-tuned adapter was uploaded to the public Hugging Face repository:

https://huggingface.co/o-arya/jobpost-qwen3-lora

The adapter was subsequently downloaded from the repository and used for inference. The saved predictions were evaluated against the test dataset and reproduced the reported standard and additional test results.

## From-Scratch Implementation: RoPE

`scratch.py` implements:

```python
apply_rope(x, positions, base=10000)
```

The implementation uses the rotate-half layout specified in the assignment, pairing dimension `i` with dimension `i + head_dim/2`.

The implementation is tested using:

```bash
python -m pytest -v test_scratch.py
```

The test suite covers comparison against an explicit reference implementation, relative-position properties, norm preservation, one-dimensional and two-dimensional position tensors, and shape and dtype preservation.

**Test result:** 9 passed.