# Augle AI submission checklist

| Assignment item | Verified status |
|---|---|
| Playwright and complex image category | 150 unique high-resolution circuit-board images. File hashes checked against the Commons manifest. |
| Foundation-model annotation | 328 Grounding DINO boxes in 147 images. Box-only run. |
| COCO structure and validation | Archived validation passed. IDs, references, geometry, dimensions, and areas checked. |
| OpenCV preprocessing and geometry | Custom COCO Dataset and shared affine handling. Vision suite reported 3 passed in 10.54s. |
| Custom PyTorch training | BoardNet, custom loss, scheduler, early-stopping logic, 20 CUDA AMP epochs. Best held-out mAP50 0.1764. |
| Experiment tracking | Scalar events verified at all 20 epochs. Sample image epochs 0, 5, 10, 15. Per-epoch sample-image requirement remains partial. |
| RAG ingestion and retrieval | Existing COCO and training metrics indexed in ChromaDB. Retrieved records captured in both scenarios. |
| Native tool execution and final demo | Gemini gemini-3.1-flash-lite passed 2/2 live scenarios. SDK regression log reports success. |
| Required files and documentation | Four source modules, exact direct dependency pins, both notebooks, tests, README, and actual demo evidence. Full original runtime transitive lock unavailable. |
| Private GitHub and reviewer access | Local reviewer files prepared. Publication and reviewer invitations await approval. |

No dataset generation, training, or live audit was repeated for finalization.
See [README.md](README.md) for setup, sample outputs, and limitations.
