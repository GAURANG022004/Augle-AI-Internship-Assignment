# Augle AI

Augle AI is an end-to-end circuit-board detection and auditing pipeline. It collects high-resolution Wikimedia Commons images, generates bounding boxes in COCO format with Grounding DINO, trains a custom PyTorch detector, and lets reviewers ask natural-language questions about the dataset and training run.

The recorded vision run collected 150 unique images, generated 328 bounding boxes, and trained BoardNet for 20 epochs on a Tesla T4. Its best validation mAP50 was 0.1764 against held-out Grounding DINO labels. The final Gemini run passed two native tool-call scenarios.

## Architecture

```mermaid
flowchart LR
    C[Wikimedia Commons] --> P[Playwright collector]
    P --> I[Unique high-resolution images and provenance]
    I --> D[Grounding DINO Tiny]
    D --> V[COCO JSON and validation]
    V --> A[Custom PyTorch Dataset and OpenCV transforms]
    I --> A
    A --> B[BoardNet GPU training]
    B --> M[Metrics, checkpoint and TensorBoard]
    V --> R[Audit chunks]
    M --> R
    R --> H[Local hash embeddings]
    H --> DB[ChromaDB retrieval]
    Q[Reviewer question] --> DB
    DB --> G[Gemini native SDK]
    G --> T[Python audit tools]
    T --> G
    G --> E[Grounded answer and audit trace]
```

| Layer | Technology |
|---|---|
| Image collection | Playwright, Chromium, Wikimedia Commons |
| Annotation | Grounding DINO Tiny, Hugging Face Transformers, COCO JSON |
| Preprocessing and training | OpenCV, NumPy, PyTorch, CUDA AMP |
| Experiment tracking | TensorBoard |
| Retrieval | Local hash embeddings, ChromaDB |
| LLM providers | Native Google Gen AI SDK for the recorded demo, with OpenAI and Anthropic CLI providers available |
| Verification | pytest for the vision suite and unittest for the Gemini SDK round trip |

## Repository layout

```text
Augle_AI_End_to_End.ipynb       Colab GPU vision workflow
Augle_AI_RAG_Final.ipynb        Colab CPU audit workflow
collect_and_annotate.py        Playwright, Grounding DINO and COCO validation
dataset.py                     COCO dataset, transforms and collation
train.py                       BoardNet, losses, evaluation and tracking
llm_auditor.py                 Retrieval, audit tools and LLM backends
run_rag_audit.py                Two-scenario Gemini demo runner
requirements.txt               Direct project dependency pins
requirements-audit.txt         Audit-only dependency pins
tests/                         Vision tests and Gemini SDK regression
data/                          COCO annotations, provenance and selected previews
runs/                          Recorded training run and TensorBoard events
outputs/                       Validation, test, training and live audit evidence
PROGRESS.md                    Submission checklist and remaining gaps
```

## Setup and reproduction

### Review the existing run

[Start with the dataset report](outputs/dataset_report.json), [training summary](outputs/training_summary.json), [live audit status](outputs/audit_status.json), [and full audit transcript](outputs/audit_demo.json). These files let you review the recorded run without a GPU, API key, or new data collection.

### Google Colab

Vision workflow

1. [Upload Augle_AI_End_to_End.ipynb](Augle_AI_End_to_End.ipynb) to Colab and select a GPU runtime.
2. Add AUGLE_COLLECTOR_CONTACT in Colab Secrets and enable notebook access. Use a contact address or URL suitable for the Commons collector.
3. Run from setup through the training cell. The notebook checks the runtime, installs required packages, runs the existing tests, collects images, validates COCO and trains BoardNet.
4. Run the archive cell to save the generated results. Use the dedicated notebook below for the final Gemini audit. The original integrated audit was configured for OpenAI and was skipped in the recorded vision run.

Audit-only workflow

1. [Upload Augle_AI_RAG_Final.ipynb](Augle_AI_RAG_Final.ipynb) to Colab and select a CPU runtime.
2. Upload the original Augle_AI_results.zip to /content.
3. Add GEMINI_API_KEY in Colab Secrets and enable notebook access. Use a Google AI Studio project with available model access and quota (free tier if available). The notebook trims credential whitespace and passes the key at runtime.
4. Run the notebook. It installs only the audit dependencies it needs, checks the SDK round trip, executes both live scenarios, and downloads Augle_AI_RAG_results.zip. It reads the existing COCO JSON and training metrics from the vision archive.

### Windows PowerShell

Use Python 3.11 x64. To reproduce only the audit, create a virtual environment and install the audit dependency set.

```powershell
py -3.11 -m venv .venv
$auglePython = ".\.venv\Scripts\python.exe"
& $auglePython -m pip install -r requirements-audit.txt
& $auglePython -m unittest discover -s tests -p test_gemini_round_trip.py -v
```

Set GEMINI_API_KEY in the process environment using your normal secret-management method. Then run the audit with the recorded inputs. Use a separate output directory to preserve the submitted evidence.

```powershell
& $auglePython run_rag_audit.py `
  --ann data/annotations.json `
  --metrics runs/boardnet_colab_20261203_071212/metrics.json `
  --out outputs/reproduction-gemini
```

For the full Windows vision workflow, use an NVIDIA driver compatible with the selected CUDA wheels. Install the matching CUDA builds of PyTorch and torchvision before installing the project requirements. The commands below are the Windows setup for the project pins. The recorded run used Colab, so use its environment record when comparing versions.

```powershell
& $auglePython -m pip install "torch==2.6.0+cu126" "torchvision==0.21.0+cu126" `
  --index-url https://download.pytorch.org/whl/cu126
& $auglePython -m pip install -r requirements.txt
& $auglePython -m pip check
& $auglePython -c "import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0)); print(torch.ones(1, device='cuda').item())"
& $auglePython -m playwright install chromium
& $auglePython -m pytest -q tests/test_pipeline.py tests/test_auditor.py
```

For a fresh run, set AUGLE_COLLECTOR_CONTACT in your environment. Keep the submitted data/ and runs/ intact by running these commands in a separate checkout with no generated data.

```powershell
& $auglePython collect_and_annotate.py scrape --target 150
& $auglePython collect_and_annotate.py annotate --no-sam --device cuda
& $auglePython collect_and_annotate.py validate
& $auglePython train.py --name boardnet_reproduction --device cuda --amp `
  --epochs 20 --img-size 320 --width 32 --batch-size 8 --workers 0 `
  --seed 42 --patience 6 --es-start-epoch 6 --monitor val_map50 --log-images-every 1
```

Reduce --batch-size if GPU memory is limited. The explicit image logging setting above applies to future runs.

## Phase 1 | Data collection and geometry

The Playwright collector searches Wikimedia Commons for circuit-board imagery. It filters for images with a short edge of at least 600 px and a long edge of at least 1,000 px. It checks repeated source titles and uses perceptual hashes to reject near-duplicates. The manifest records source pages, download URLs, attribution, license URLs, dimensions, and checksums.

Grounding DINO Tiny detects circuit boards, microchips, capacitors, and connectors. The recorded run used bounding boxes only, with SAM disabled. COCO validation checks image and category references, dimensions, box geometry, and area before training. The dataset uses OpenCV for letterbox resizing, normalization, and affine augmentation.

### Box transformations

A COCO box is stored as (x, y, w, h) in pixel coordinates. Convert it to the four corners (x,y), (x+w,y), (x,y+h), and (x+w,y+h). If the resized image has effective scales s_x and s_y and padding offsets p_x and p_y, the letterbox transform is:

```text
L = [ s_x   0   p_x ]
    [  0   s_y  p_y ]
    [  0    0    1  ]
```

For a subsequent affine augmentation A, transform each homogeneous corner with p' = A L p. Use the minimum and maximum transformed x and y coordinates to form the new axis-aligned box. Clip that box to the output canvas, discard boxes that no longer meet the geometry checks, and derive its new width and height from the clipped coordinates. Mapping all four corners handles rotations and shears, for which transforming just the original top-left and bottom-right corners can give the wrong envelope.

Image warping and label geometry use the same spatial mapping, with the coordinate conversion needed for OpenCV's pixel-center convention. When polygon labels are supplied, the dataset transforms and rasterizes them and derives mask-based boxes from surviving pixels. The recorded dataset contained no segmentation masks.

### Recorded dataset

| Category | Boxes |
|---|---:|
| Circuit board | 164 |
| Microchip | 105 |
| Capacitor | 41 |
| Connector | 18 |
| Total | 328 |

The run produced boxes in 147 of 150 images. The archived COCO validation log reports a pass.

[COCO JSON](data/annotations.json) · [Provenance and licenses](data/scrape_manifest.json) · [COCO validation log](outputs/coco_validation.log)

| Recorded preview 1 | Recorded preview 2 | Recorded preview 3 |
|---|---|---|
| ![Overlay 0000](data/preview/img_0000.jpg) | ![Overlay 0001](data/preview/img_0001.jpg) | ![Overlay 0002](data/preview/img_0002.jpg) |

## Phase 2 | BoardNet training

The custom PyTorch Dataset parses COCO annotations and emits image and detector targets. PyTorch's DataLoader batches them through the project's collation path. The training script records a seeded train/validation split and runs a manual optimizer and evaluation loop.

BoardNet uses a stride-two 5×5 stem to incorporate local context early, followed by four encoder stages with residual 3×3 convolutions. The deeper stages and dilation expand the receptive field. Three skip fusions bring higher-resolution features back into the decoder, which helps preserve detail for small components. The stride-four head predicts class-center heatmaps, box sizes, and subpixel offsets. The network is initialized from scratch and uses no pretrained backbone.

The objective combines a focal heatmap loss, size and offset regression, and generalized IoU. AdamW, gradient clipping, warmup followed by cosine learning-rate decay, and validation-based early stopping are implemented in the manual loop. The recorded run used CUDA AMP on a Tesla T4, monitored validation mAP50, and reached its 20-epoch limit.

### Recorded training results

| Metric | Epoch index 0 | Best epoch index 18 | Final epoch index 19 |
|---|---:|---:|---:|
| Training loss | 27.2748 | 6.3548 | 6.2115 |
| Validation loss | 24.4552 | 7.4495 | 7.4833 |
| Validation mAP50 | 0.0000 | 0.1764 | 0.1538 |

| Class | AP50 at best epoch |
|---|---:|
| Circuit board | 0.3385 |
| Microchip | 0.3672 |
| Capacitor | 0.0000 |
| Connector | 0.0000 |

Validation mAP50 measures agreement with held-out automatically generated labels. No independent manual ground-truth review was recorded.

[Training log](outputs/training.log) · [Training summary](outputs/training_summary.json) · [Full epoch metrics](runs/boardnet_colab_20261203_071212/metrics.json) · [Split](runs/boardnet_colab_20261203_071212/split.json) · [Best checkpoint](runs/boardnet_colab_20261203_071212/best.pt)

### TensorBoard

Open the recorded scalar curves and image samples with TensorBoard. If you used the audit-only dependency set, install tensorboard==2.18.0 in that environment first.

```powershell
& $auglePython -m tensorboard.main --logdir runs/boardnet_colab_20261203_071212/tb
```

The Scalars tab shows the recorded training-loss, validation-loss, and validation-mAP50 curves. The Images tab shows the logged sample images. The original notebook set --log-images-every 5, so the image record does not cover every epoch. The training script's log_images_every default is already 1. Future Colab runs should remove the notebook override or pass --log-images-every 1 explicitly. Historical events remain as recorded.

[Recorded TensorBoard event file](runs/boardnet_colab_20261203_071212/tb/events.out.tfevents.1796281945.a231f116c32d.4598.0)

## Phase 3 | RAG auditor

The auditor ingests the COCO JSON and training metrics and divides them into semantic chunks, including dataset, category, image, and epoch records. The recorded workflow uses local hash embeddings and ChromaDB cosine retrieval. The retrieved records provide context and citation IDs. The Python tools calculate exact statistics from the full structured data.

Gemini receives the question, relevant chunks, and the tool declaration. The native SDK backend preserves the original model response, including any thought signatures on function-call parts. The auditor executes the requested Python function and returns a structured result in the next turn with the corresponding function name and provider-supplied ID when present. Gemini then produces the final answer. The SDK regression exercises this round trip using an offline HTTP fixture. The live audit trace is separate from that fixture.

## Recorded end-to-end demonstration

The vision notebook and the audit-only notebook form one linked workflow: the latter consumes the original vision archive, including its COCO annotations and training metrics. The recorded outputs are linked in the dataset and training sections above and in the audit section below.

### Recorded live demonstration

The final Colab audit used gemini-3.1-flash-lite and reported 2/2 live scenarios passed.

| Scenario | Query focus | Evidence in the transcript |
|---|---|---|
| find_small_boxes | Call the function with top_n=3 and report how many boxes were checked and flagged, with the size criteria. | Exact question, retrieved chunk IDs and text, returned tool arguments, Python result, accepted follow-up, and Gemini's final answer. |
| class_distribution | Call the function and report per-class counts and whether any classes are missing or underrepresented. | Exact question, retrieved chunk IDs and text, returned tool arguments, Python result, accepted follow-up, and Gemini's final answer. |

For each scenario, open scenarios[] in the transcript. Read question, retrieved_chunks, native_calls, tool_results, and answer together. The runner checks that the final answer cites an exact retrieved chunk ID and names the executed tool. For numerical claims, compare the answer with the structured Python response. For contextual claims, read the cited chunk text. The citation check alone does not establish that every statement is supported.

Full live questions, retrieved chunks, [tool results and answers](outputs/audit_demo.json) · [Final audit status](outputs/audit_status.json) · [Offline SDK regression log](outputs/rag_regression.log)

## Tests and evidence

| Check | Recorded result |
|---|---|
| COCO validation | [Passed. Log](outputs/coco_validation.log) |
| Vision-related pytest suite | 3 passed in 10.54 s. Covers affine alignment, synthetic training, [and missing-class imbalance. Log](outputs/pytest.log) |
| Gemini SDK round-trip regression | Passed. Covers serialization of original model content, thought signatures, tool IDs, arguments, [and function responses in both scenarios. Log](outputs/rag_regression.log) |
| Live Gemini audit | 2/2 [passed. Status](outputs/audit_status.json) · [Transcript](outputs/audit_demo.json) |
| Colab runtime | [Tesla T4 for vision training. GPU record](outputs/gpu.json) · [Installed package record](outputs/environment.json) |

## Assignment compliance

| Assignment requirement | Implementation and evidence | Status |
|---|---|---|
| Systematic Playwright collection of at least 150 high-resolution images | Commons collector, 150 unique circuit-board images, dimensions and checksums in the manifest | Met |
| Open-source foundation model and automatic boxes and/or masks | Grounding DINO Tiny produced 328 boxes. The assignment permits boxes. | Met |
| Strict COCO JSON and validation before training | Archived COCO file and passing validation log | Met |
| OpenCV resizing, normalization, affine transforms, and aligned labels | Shared image/label geometry, affine regression test, and mask-handling code | Met for recorded box workflow |
| Custom PyTorch Dataset/DataLoader reading COCO | Custom parser, dataset and collation with training integration | Met |
| Custom CNN and documented depth, kernels and skip connections | BoardNet architecture and rationale above | Met |
| Manual loop, custom loss, scheduler and early stopping | Implemented in train.py; the recorded run reached the epoch limit | Met |
| TensorBoard or W&B curves and augmented samples at each epoch checkpoint | TensorBoard scalars recorded; samples logged every five epochs | Partial |
| Ingest COCO and metrics, chunk and embed into a vector store | ChromaDB-backed retrieval over both recorded inputs | Met |
| Natural-language statistical queries grounded in retrieval | CLI and recorded retrieved chunks, Python outputs and final answers | Met for the two recorded scenarios |
| Python area/statistics tooling and two distinct native tool-call demos | find_small_boxes and class_distribution passed in the final Gemini run | Met |
| Required source files and exact dependency versions | All named deliverables and pinned direct dependencies are included. The historical environment was not fully locked. | Direct pins met; full runtime reproducibility remains limited |
| Professional README with an end-to-end run and logged outputs | Recorded output tables and links to the vision and Gemini evidence | Met once linked evidence is available to the reviewer |
| Private GitHub repository and reviewer access | Requires publication and reviewer access before the deadline | Pending submission |

## Limitations and next work

- Label quality. The recorded validation set uses Grounding DINO labels. Independently review a representative validation subset before interpreting mAP50 as real-world detector accuracy.
- Class imbalance. Capacitor and connector AP50 were zero at the best epoch. Examine class-specific label quality and add reviewed examples before drawing conclusions about those classes.
- Logging cadence. Preserve the original TensorBoard record. Set the future notebook run to log augmented samples at every epoch.
- Reproducibility. Direct project and audit dependencies are pinned. The successful Colab runtime used its own compatible package versions, and the saved environment covers selected packages rather than a complete transitive lock. The original metrics contain Infinity in the epoch-zero gradient-norm diagnostic. Reported loss and mAP50 values are finite. Strict JSON consumers may need a derived sanitized metrics copy.
- Hosted inference. The replay requires Gemini model access and available project quota. The submitted trace remains reviewable without an API key.

## Access the full dataset and original results

The private repository includes the COCO annotations, provenance manifest, selected overlays, training evidence and live audit transcript. The complete collected images are in the original Augle_AI_results.zip. Obtain it through the access-controlled artifact link supplied with the submission. Extract it outside the repository to review the original files, or upload the intact ZIP to /content for the audit-only notebook. The manifest identifies each image's origin, attribution and license.

## Development disclosure

AI assistance was used for implementation, debugging and documentation. The reported results come from the recorded Colab runs. The assignment PDF identifies the work as individual and does not state an AI-use or disclosure rule. Follow any separate assessment instructions provided by the organizer.
