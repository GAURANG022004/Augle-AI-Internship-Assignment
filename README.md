# Augle AI | Circuit-board detection and dataset auditing

Augle AI collects circuit-board photos, generates COCO bounding boxes with Grounding DINO,
trains a custom PyTorch detector, and audits dataset health through retrieval and native
Gemini function calls.

## Setup and reproduction

- **Review the recorded run.** Start with the [training summary](outputs/training_summary.json),
  [live audit transcript](outputs/audit_demo.json), [audit status](outputs/audit_status.json),
  [unit test log](outputs/pytest.log), and [SDK regression log](outputs/rag_regression.log).
- **Run only the auditor in Colab.** Open `Augle_AI_RAG_Final.ipynb` on a CPU runtime, upload
  the original `Augle_AI_results.zip` to `/content`, add `GEMINI_API_KEY` in Colab Secrets,
  enable notebook access, and run the notebook. The API key is read at runtime. Use an
  authorized free-tier Gemini project. This workflow reuses the original COCO and metrics.
- **Run only the auditor locally.** In a Python 3.11 virtual environment, install
  `python -m pip install -r requirements-audit.txt`, set `GEMINI_API_KEY` in the environment,
  and run the command below. The existing OpenAI and Anthropic CLI providers remain available.
- **Reproduce the vision pipeline.** Open `Augle_AI_End_to_End.ipynb` in Colab, select a GPU
  runtime, configure `AUGLE_COLLECTOR_CONTACT` in Secrets, and run through the training cell.
  Its original integrated audit cell is optional for vision reproduction. Use the dedicated
  Gemini notebook for the final auditor demo. Direct project dependencies are in
  `requirements.txt`. The [recorded Colab environment](outputs/environment.json) lists
  observed runtime versions.

```bash
python run_rag_audit.py --ann data/annotations.json --metrics runs/boardnet_colab_20261203_071212/metrics.json
python -m unittest discover -s tests -p test_gemini_round_trip.py -v
python -m tensorboard.main --logdir runs/boardnet_colab_20261203_071212/tb
```

## Architecture

- Playwright collects Commons images with source and license metadata. The collector checks
  dimensions and uses perceptual hashes for deduplication. Grounding DINO Tiny produces
  zero-shot boxes for four classes. This run used box-only annotations with SAM disabled.
- The custom COCO dataset uses OpenCV letterboxing, normalization, and a shared homogeneous
  transform for images and labels. Excerpts from the three passing tests cover affine geometry,
  a synthetic training smoke run, and missing-class imbalance.
- BoardNet uses a stride-two 5x5 stem for early context, four residual encoder stages with
  3x3 convolutions, dilation in the deepest stage, and three skip fusions to retain spatial
  detail. Its stride-four head predicts class centers, box dimensions, and subpixel offsets.
  A manual PyTorch loop uses focal, regression, and GIoU losses with AdamW, a warmup/cosine
  scheduler, early stopping logic, CUDA AMP, and TensorBoard.
- The auditor embeds COCO and epoch chunks with a local hash embedder and indexes them in
  ChromaDB. Gemini requests exact Python statistics through its native SDK. The auditor
  replays Gemini's original model content, preserving its thought signatures, then sends
  structured function results in order before asking for the grounded answer.

## Recorded end-to-end demo

### Dataset and tests

Collected **150 unique high-resolution Wikimedia Commons images** and generated **328 boxes
across 147 images**. COCO validation passed.
The vision test run reported **3 passed in 10.54s**.

| Class | Boxes |
|---|---:|
| circuit board | 164 |
| microchip | 105 |
| capacitor | 41 |
| connector | 18 |

[COCO JSON](data/annotations.json) · [Source and licensing manifest](data/scrape_manifest.json) · [Preview 1](data/preview/img_0000.jpg), [Preview 2](data/preview/img_0001.jpg), [Preview 3](data/preview/img_0002.jpg)

### BoardNet on Colab Tesla T4

The run completed **20 epochs** on a 120/30 train/validation
split. Best validation mAP50 was **0.1764** at zero-based epoch
**18**. Training loss was **6.3548** and validation loss
was **7.4495** at that epoch.

| Class | Best-epoch AP50 |
|---|---:|
| circuit board | 0.3385 |
| microchip | 0.3672 |
| capacitor | 0.0000 |
| connector | 0.0000 |

[Checkpoint](runs/boardnet_colab_20261203_071212/best.pt) · [Metrics](runs/boardnet_colab_20261203_071212/metrics.json) · [TensorBoard events](runs/boardnet_colab_20261203_071212/tb/events.out.tfevents.1796281945.a231f116c32d.4598.0)

### Native Gemini audit

`gemini-3.1-flash-lite` passed **2/2** live scenarios and the SDK round-trip regression passed.
The complete [audit transcript](outputs/audit_demo.json) includes retrieved chunks,
provider-generated calls, structured Python results, and final answers.

#### `find_small_boxes`

Observed arguments `{"top_n": 3}`. Retrieved chunks: `metrics::summary`, `summary`, `category::circuit board`, `category::microchip`, `category::capacitor`, `category::connector`.

> **Verdict:** No small boxes were detected under the current criteria.
> 
> **Evidence:**
> *   **Tool Analysis:** Using the `find_small_boxes` tool (top_n=3), I checked all **328** annotations present in the dataset [summary].
> *   **Criteria:** The tool utilized a size threshold of **max_rel_area: 0.0005** and **min_side_px: 8**.
> *   **Result:** **0** boxes were flagged as small, indicating that all annotations currently meet the minimum size requirements for effective object detection.
> 
> **Remediation Steps:**

#### `class_distribution`

Observed arguments `{}`. Retrieved chunks: `metrics::summary`, `category::microchip`, `category::capacitor`, `category::connector`, `category::circuit board`, `metrics::epochs_10-14`.

> **Verdict:** The dataset is significantly imbalanced and requires intervention.
> 
> **Evidence:**
> Using the `class_distribution` tool, the distribution of the 328 total annotations is as follows:
> *   **circuit board:** 164 (50.0%)
> *   **microchip:** 105 (32.0%)
> *   **capacitor:** 41 (12.5%)
> *   **connector:** 18 (5.5%)


## Limitations and artifact access

- The validation labels were generated by Grounding DINO. No independent manual label review
  was recorded. AP50 measures agreement with those labels. Capacitor and connector AP50
  were zero at the best epoch.
- TensorBoard contains loss and mAP50 at all 20 epochs. Sample image events occurred at
  zero-based epochs **0, 5, 10, 15**. The run was configured to log
  images every 5 epochs, so it does not satisfy a literal per-epoch image requirement.
- The raw training metrics preserve nonfinite diagnostic values at epoch index 0, `train_grad_norm`. The
  recorded losses and mAP50 are finite. Direct dependencies are pinned. The original runtime
  record covers selected installed versions rather than a full transitive lock.
- The private repository includes COCO, provenance, selected previews, the checkpoint,
  TensorBoard events, and the complete audit. For the full image dataset, request the original
  `Augle_AI_results.zip` through the access-controlled link supplied with the submission.
