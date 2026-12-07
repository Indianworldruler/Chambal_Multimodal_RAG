# Chambal Pump Sets Manufacturing – Multimodal RAG for Service Manuals

## V4.1 local experimental system

A fully local service-manual assistant using the original 66-page **Grundfos KPL, KWM – Service Instructions** and the supplied 150-question dataset (83 text, 45 diagram, 22 table). Streamlit, the command line and the six notebooks use the same backend. No API key or cloud inference is needed. V4.1 changes verification, focused OCR and grading while retaining the `enhanced-v4` index schema. Previous evaluation runs are not overwritten.

## Run on the existing Mac installation

For every command in this README use the **standalone macOS Terminal**, current directory `Chambal_Multimodal_RAG` (the folder containing `app.py`), Conda environment `chambal-rag`. Stop Streamlit before preparation or CLI evaluation. Do not change directories if already at the project prompt.

```bash
conda activate chambal-rag
python prepare.py --status
```

For an existing `enhanced-v4` index, no preparation is required for V4.1. Quit VS Code and other memory-intensive applications on the 8 GB Mac before starting. Keep the same runtime settings throughout evaluation:

```bash
export RAG_IMAGE_EDGE=700
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TOKENIZERS_PARALLELISM=false
export PYTORCH_ENABLE_MPS_FALLBACK=1
export RAG_DEVICE=auto
```

```bash
python -m streamlit run app.py --server.fileWatcherType none
```

Open the printed local URL (normally http://localhost:8501). Select **RAG assistant** and choose M1–M4. Requested and executed approaches, answer, safety warning, citations, evidence method and diagnostics are shown separately. The **System setup** page displays cache/index status and the caption audit. Stop with Control+C in the Terminal running the app.

## First installation or recovery only

For a new Apple Silicon installation, use macOS Terminal in the extracted project folder. Install Python 3.11 with Conda and Tesseract with Homebrew if they are missing. The existing project environment does not need reinstallation.

```bash
conda create -n chambal-rag python=3.11
conda activate chambal-rag
brew install tesseract
python -m pip install -r requirements.txt
python prepare.py --download --enhance
```

The explicit `--download` option is required to fetch missing weights. Inference uses local files only. The model revisions are recorded under `storage/models/*/ready.txt`. For a complete V3 index, upgrade incrementally using `caffeinate -i python prepare.py --upgrade-v4` in the same Terminal. This reuses existing captions, OCR, and CLIP vectors. `--status` does not load the models. `--refresh-captions PAGES` (for example `11` or `all`) and `--retry-rejected` are maintenance options only; do not use them during a frozen experiment. `--force-structured` with `--upgrade-v4` rebuilds structured evidence, not captions. Published index generations and completed checkpoints are retained. Never delete `storage/` during recovery without backups.

## Architecture

| Approach | Enhanced local implementation |
|---|---|
| M1 | Layout-aware text + OCR fallback, MiniLM semantic/lexical retrieval, structured printed code records, condition-preserving extraction. No image or diagram-caption inference. |
| M2 | M1 plus cached captions, vector geometry and spatial OCR annotations. Text-only at query time. |
| M3 | CLIP + metadata + semantic/lexical page ranking, up to four pages, focused vision inference, structured native table/legend/code and OCR support. Bounded nearby label recovery is query-time only. Native fallbacks are disclosed. |
| M4 | Explicit cues plus semantic routing; text → M2, diagram/table → M3. Conservative text preference for weak classification ties. |

V4.1 makes scoped visual-only direction verification depend on image evidence rather than a text judge that cannot see the figure. It still requires matching figure identity, recognised label anchors, two distinct views and image support judgement, and flags human review. Native prose fallback maps a proposed answer to a unique source sentence rather than reporting a loose paraphrase. Printed component answers return requested fields, with source citations. None of these automated checks guarantees correctness. Complex cable positioning, unsupported layouts and low-confidence OCR can still cause abstention. These are enhanced experimental architectures, not exact copies of the supplied industrial pilot designs.

## Models and resource budget

| Role | Local checkpoint |
|---|---|
| Text embeddings | sentence-transformers/all-MiniLM-L6-v2 |
| Image embeddings | openai/clip-vit-base-patch32 |
| Text model and local judge | Qwen/Qwen2.5-0.5B-Instruct |
| Vision and captions | HuggingFaceTB/SmolVLM-500M-Instruct |

Model weights occupy several GB. Leave a precautionary 10 GB of available disk space for swap and temporary files; actual needs vary. One model is retained at a time. Metal is selected when available; for unsupported MPS operations set `RAG_DEVICE=cpu` in the same Terminal before restarting (slower, possibly higher memory). `--server.fileWatcherType none` avoids the Streamlit/PyTorch watcher conflict. Do not run a CLI evaluation and Streamlit evaluation simultaneously.

## Verification and evaluation

In the same macOS Terminal and environment, with Streamlit stopped, run the offline regression tests (real PDF extraction, selected mocked-model checks; no downloaded weights required):

```bash
python -m unittest discover -s tests -v
```

Run a question through the CLI if needed:

```bash
python ask.py M4 "Who may install a pump in a pit?"
```

In Streamlit choose **Actual RAG evaluation**, **All**, 15 questions per approach (60 records), then review the results and diagnostic files. The previous V4 six-question sample is now marked development-exposed, so a fresh sample is used. For the full experiment choose 150 questions per approach (600 records). Alternatively use these commands in the same Terminal with the app stopped:

```bash
caffeinate -i python evaluate.py --approach all --limit 15
caffeinate -i python evaluate.py --approach all --limit 150
```

Run them separately; inspect the first result before starting the second. The deterministic, category-balanced order is nested. Full runs contain all 150 IDs; the exposure tracker defers known development IDs, but other questions are not guaranteed independent. A code/index/dataset change creates a different run folder; do not mix versions. If interrupted, resume with the same options, code, index and environment. Each answer is committed to SQLite before continuing; exports are generated when the run finishes or exits through its cleanup path. Earlier runs remain separate.

The dashboard and `results/<run-id>/` expose provisional accuracy, grounded correct rate (all reference citations), category and weighted accuracy, partial/uncertain/abstained counts, retrieval/citation hits, routing, latency, native/OCR assistance, `evaluation_results.csv`, `error_analysis.csv`, `diagnostics.jsonl`, and `checkpoint.sqlite`. A review worksheet is available for manual grading; it does not overwrite automatic results. Review flagged and safety-sensitive answers with the original source. Do not treat uncertain grades as confirmed errors. The supplied 55/30/15 industrial pilot mix is used only for weighted accuracy; measured local results and pilot INR estimates are distinct.

## Notebooks and submission

The six updated notebooks under `notebooks/` cover problem analysis, M1, M2, M3, M4 and evaluation. In the same standalone Terminal, with Streamlit stopped, launch `python -m jupyter lab` and open the notebooks. The demonstration notebooks invoke live inference only when their cells are run. Notebook 06 loads saved evaluation data by default; its optional evaluation is explicitly disabled. Execute them individually to avoid simultaneous model loads. Notebook outputs must be generated on the local machine; no measured outputs have been fabricated.

`documentation/recommendation.md` explains the original pilot assumptions, enhanced architecture, safety controls, and how to decide the local recommendation after evaluation. The original manual, dataset and earlier evaluation records are unchanged. The project is educational and not a substitute for manufacturer instructions or authorised service personnel.
