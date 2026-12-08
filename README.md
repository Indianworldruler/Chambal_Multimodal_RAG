# Chambal Multimodal RAG – Service Manual Assistant

**Chambal Pump Sets Manufacturing | Multimodal Retrieval-Augmented Generation (RAG) | V4.1**

An interactive service-manual assistant for the 66-page *Grundfos KPL, KWM – Service Instructions*. The project implements four RAG approaches for answering questions about text, engineering diagrams and tables, with original-page references and evidence verification. It uses local open-weight AI models and does not require an API key or a paid inference service.

**[Open the hosted Streamlit application](https://chambalmultimodalrag-fvxzjw9csessgtvbnwq6sq.streamlit.app/)** · **[View the GitHub repository](https://github.com/Indianworldruler/Chambal_Multimodal_RAG)**

> [!IMPORTANT]
> The hosted application is intended for convenient demonstrations. M3 and M4 (when routed to M3) perform resource-intensive visual inference and may be slow, exceed the hosting memory limit or cause the application to become temporarily unavailable. For reliable access to the full implementation, clone the project and run it locally. Local execution is also subject to the device's available memory.

## Index / Table of contents

1. [Choose how to run the application](#1-choose-how-to-run-the-application)
2. [System requirements and prerequisites](#2-system-requirements-and-prerequisites)
3. [Install Git, Git LFS, Conda and Tesseract](#3-install-git-git-lfs-conda-and-tesseract)
4. [Clone or update the GitHub project](#4-clone-or-update-the-github-project)
5. [Create the Python environment and install dependencies](#5-create-the-python-environment-and-install-dependencies)
6. [Verify models, manual and prepared indexes](#6-verify-models-manual-and-prepared-indexes)
7. [Prepare missing resources if necessary](#7-prepare-missing-resources-if-necessary)
8. [Memory optimisation and launch Streamlit locally](#8-memory-optimisation-and-launch-streamlit-locally)
9. [How to use the RAG assistant](#9-how-to-use-the-rag-assistant)
10. [Guide to the six workspace sections](#10-guide-to-the-six-workspace-sections)
11. [Sample questions for M1, M2, M3 and M4](#11-sample-questions-for-m1-m2-m3-and-m4)
12. [Troubleshooting local installation and execution](#12-troubleshooting-local-installation-and-execution)
13. [Troubleshooting the hosted Streamlit application](#13-troubleshooting-the-hosted-streamlit-application)
14. [Optional testing and evaluation commands](#14-optional-testing-and-evaluation-commands)
15. [Project directory structure](#15-project-directory-structure)
16. [Safety, limitations and useful references](#16-safety-limitations-and-useful-references)

## 1. Choose how to run the application

| | Hosted Streamlit (quick access) | Local Streamlit (recommended) |
|---|---|---|
| Access | Open the hosted link in a browser | Clone the repository and start `app.py` |
| Installation | None for visitors | Python, dependencies, Git LFS and Tesseract |
| Inference | On the hosting server | On the user's computer |
| M1 / M2 | Suitable for initial demonstrations | Supported |
| M3 / M4 | Available, but visual queries may exceed server memory | Supported, subject to local resources |
| Live batch evaluation | Disabled in Cloud mode | Available |
| Internet | Needed to access the hosted app | Needed for initial downloads; inference uses local files |
| API key | Not required | Not required |

**Option A – Direct access:** Open [the Streamlit application](https://chambalmultimodalrag-fvxzjw9csessgtvbnwq6sq.streamlit.app/). If the app is sleeping or starting, allow the platform to finish starting it. Continue to [Section 9](#9-how-to-use-the-rag-assistant) for usage, or [Section 13](#13-troubleshooting-the-hosted-streamlit-application) if it does not load.

**Option B – Local access:** Follow Sections 2–8 in order. This is the preferred option for exploring all four approaches and running the complete experimental workspace.

## 2. System requirements and prerequisites

The local implementation was developed and tested on an Apple Silicon MacBook Air M1 with 8 GB unified memory, macOS 14.5 and Python 3.11. The following are practical recommendations, not guaranteed minimum requirements.

| Requirement | Recommendation |
|---|---|
| Operating system | macOS (Apple Silicon tested); Linux is an alternative |
| Windows | Use WSL2 with Ubuntu; native Windows is not the documented execution path because the project uses POSIX file locks and process handling |
| Python | **3.11**, to match the pinned packages |
| RAM | 8 GB can work with limited background processes; 16 GB or more is preferable for visual inference |
| Disk space | Allow at least 10 GB free for source files, weights, dependencies, indexes and temporary data; more may be needed |
| GPU | Optional; Apple Metal (MPS) is selected when available. CPU fallback is supported |
| Git / Git LFS | Required for retrieving the repository's large binary resources |
| Tesseract OCR | Required for OCR preparation and query-time visual label recovery; English language data (`eng`) |
| Browser | A current browser for the Streamlit interface |

The four model weight files occupy about 2.5 GiB in total, before other files and Python dependencies. Runtime memory can be considerably greater than their disk size. Leave room for temporary files and swap. Do not use another Python version merely because it is the newest release.

### Terminal convention

All shell commands below are for the **standalone macOS Terminal** (or a Linux/WSL terminal if using Ubuntu). Use the folder and environment stated above each block. After cloning, the working directory must be `Chambal_Multimodal_RAG`, which contains `app.py`. Stop any running local Streamlit session before installing dependencies, preparing indexes or starting a CLI evaluation. Do not type the shell prompt or the `(chambal-rag)` prefix as part of a command.

## 3. Install Git, Git LFS, Conda and Tesseract

Skip tools that are already installed and working. Do not reinstall the operating system, upgrade all Homebrew packages or delete existing Python environments to run this project.

### 3.1 Git

**Terminal:** macOS Terminal; any directory; no project environment required.

```bash
git --version
```

If Git is unavailable on macOS, install Apple's command-line tools:

```bash
xcode-select --install
```

Follow the installer, then check `git --version` again. Ubuntu/WSL users can install Git along with the other system dependencies in Section 3.4.

### 3.2 Conda

If Conda is missing, download the appropriate installer from the [official Miniconda installation guide](https://www.anaconda.com/docs/getting-started/miniconda/install). On an M1/M2/M3/M4 Mac, use the macOS ARM64 (Apple Silicon) installer rather than the Intel installer. An existing Anaconda, Miniconda or compatible Conda installation can be reused.

**Terminal:** macOS Terminal; any directory; no project environment required.

```bash
conda --version
```

If Conda is installed but `conda activate` does not work with the default macOS Zsh shell, initialise it, then open a new Terminal window:

```bash
conda init zsh
```

For a new installation, follow the installer's shell-initialisation instructions if the `conda` command itself is not yet on PATH. On Bash, use `conda init bash` instead.

### 3.3 Git LFS and Tesseract on macOS

**Terminal:** macOS Terminal; any directory; no project environment required if installing system tools.

```bash
git lfs version
tesseract --version
tesseract --list-langs
```

Check for `eng` in the language list. If Homebrew is installed and working, install only missing tools:

```bash
brew install git-lfs tesseract
```

If Homebrew is not installed, use [its official installation instructions](https://brew.sh/) or the alternatives below. Homebrew is not mandatory.

**Alternative when Homebrew is slow or tries to build many dependencies:** install the precompiled Git LFS binary from [official Git LFS releases](https://github.com/git-lfs/git-lfs/releases), selecting macOS ARM64 for Apple Silicon. Follow the [installation instructions](https://docs.github.com/en/repositories/working-with-files/managing-large-files/installing-git-large-file-storage), verify the release checksum and ensure the binary's directory is on PATH. This avoids the lengthy Homebrew compilation encountered during development. You can also install Git LFS and Tesseract through Conda as described below.

**Alternative using Conda:** if you wish to use Conda for both system tools, create the project environment now (skip creation if it already exists). Run from macOS Terminal in any directory:

```bash
conda create -n chambal-rag -c conda-forge python=3.11 git-lfs tesseract
conda activate chambal-rag
```

For an existing `chambal-rag` environment missing these tools, activate it and install the missing package(s) with `conda install -c conda-forge git-lfs tesseract` before installing the pinned Python dependencies. Review Conda's proposed changes before accepting; do not unnecessarily modify a working environment. These packages are alternative installation methods, not additional requirements if the commands already work.

Verify the tools in the same environment:

```bash
git lfs version
tesseract --version
tesseract --list-langs
```

If using a Conda-installed Git LFS binary, keep that environment active for Git operations involving LFS resources.

### 3.4 Ubuntu / WSL alternative

**Terminal:** Ubuntu/Linux/WSL shell; any directory; no project environment required. Install the Linux system tools (administrator access required):

```bash
sudo apt update
sudo apt install git git-lfs tesseract-ocr tesseract-ocr-eng
```

Install the appropriate Linux Conda distribution using the official guide in Section 3.2. Use the following project commands in the Ubuntu/WSL terminal, not Windows Command Prompt or PowerShell. WSL and other Linux systems have not been separately validated end to end for this release.

### 3.5 Initialise Git LFS

**Terminal:** macOS Terminal or Ubuntu/WSL; any directory; activate the Conda environment first only if Git LFS was installed there.

```bash
git lfs install
git lfs version
```

Git LFS must be available before cloning. A successful `git lfs version` confirms installation, not that all remote model files have been downloaded.

## 4. Clone or update the GitHub project

### 4.1 First-time download (clone)

**Terminal:** macOS Terminal or Ubuntu/WSL; start in the folder where the project should be created (e.g. Desktop on macOS or your home directory on Linux); use `chambal-rag` if Git LFS was installed there, otherwise any environment is fine.

```bash
git clone https://github.com/Indianworldruler/Chambal_Multimodal_RAG.git
cd Chambal_Multimodal_RAG
git lfs pull
```

`git clone` creates a new project folder. `git lfs pull` retrieves the large files for the checked-out branch, including the prepared model weights, index arrays and rendered page images where published. Several gigabytes may need to be downloaded. Use a stable connection and sufficient free disk space. Do not run `git clone` repeatedly inside the project folder.

Verify the checkout:

```bash
pwd
ls -la
git lfs ls-files
```

The project folder should contain `app.py`, `prepare.py`, `requirements.txt`, `src/`, `manuals/`, `dataset/` and the other project resources. Check that the expected LFS files are present (Section 6).

> Prefer Git clone with Git LFS over GitHub's **Download ZIP** button. A source archive may contain small LFS pointer files rather than the actual binary model weights and indexes, depending on repository settings.

### 4.2 Updating an existing local copy (pull)

**Terminal:** macOS Terminal or Ubuntu/WSL; existing `Chambal_Multimodal_RAG` directory; `chambal-rag` if using its Git LFS binary. Stop the running app first.

```bash
git status
```

If you have local modifications, preserve them before pulling; do not reset or discard files. If the working tree is clean and the correct branch is checked out:

```bash
git pull --ff-only
git lfs pull
```

Reinstall dependencies only if the dependency file has changed, then repeat the readiness check. Do not overwrite `storage/` or `results/` manually. An update may change the evaluation fingerprint, so keep older evaluation exports separately.

## 5. Create the Python environment and install dependencies

A dedicated environment prevents package conflicts with other projects. The recommended name is `chambal-rag`.

**Terminal:** standalone macOS Terminal or Ubuntu/WSL; `Chambal_Multimodal_RAG` directory; start from the base Conda environment. If the environment was already created in Section 3, skip the creation command.

```bash
conda create -n chambal-rag python=3.11
conda activate chambal-rag
python --version
python -m pip --version
```

Expected Python version: `3.11.x`. Confirm that pip belongs to the same environment. Then install all Python dependencies from the supplied file.

**Terminal:** same project directory; active `chambal-rag` environment.

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip check
```

The project pins compatible versions of PyTorch (2.6.0), torchvision (0.21.0), Transformers (4.51.3), NumPy (1.26.4), PyArrow (19.0.1), Streamlit (1.45.1) and other packages. The complete list is in `requirements.txt`. In particular, the NumPy/PyArrow pairing avoids the binary compatibility problem encountered during development.

Verify key dependencies:

```bash
python -c "import sys, torch, numpy, pyarrow, transformers, streamlit; print(sys.executable); print(sys.version); print('torch', torch.__version__, '| numpy', numpy.__version__, '| pyarrow', pyarrow.__version__, '| transformers', transformers.__version__, '| streamlit', streamlit.__version__)"
tesseract --version
tesseract --list-langs
```

### Alternative: Python virtual environment (`venv`)

Use this only if Conda is not desired and a working Python 3.11 interpreter, Git LFS and Tesseract are already installed separately. **Choose one environment method, not both.** Do not activate a venv inside the Conda project environment.

**Terminal:** macOS Terminal or Ubuntu/WSL; `Chambal_Multimodal_RAG` directory; no active project environment.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python --version
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip check
```

For all subsequent local commands, the active `.venv` replaces `chambal-rag`. To exit a venv use `deactivate`; to exit Conda use `conda deactivate`. Neither command deletes the environment.

## 6. Verify models, manual and prepared indexes

**Terminal:** macOS Terminal or Ubuntu/WSL; project directory; active `chambal-rag` (or `.venv`).

```bash
python prepare.py --status
```

The desired status includes:

- `Manual: True` and all four model repository names marked `True`.
- `pages`, `ocr` and `native` counts corresponding to the 66-page source manual.
- Prepared caption and spatial-evidence checkpoints.
- `Active index schema: enhanced-v4` and `M1: True`, `M2: True`, `M3: True`.

M4 does not require a separate index: it routes queries to M2 or M3. The presence of `ready.txt` only confirms that preparation previously recorded model availability; it does **not** prove that the actual binary weights are present and readable. Similarly, an index status of `True` checks file existence, not full integrity.

Check the binary files:

```bash
ls -lh storage/models/writer/model.safetensors
ls -lh storage/models/text/model.safetensors
ls -lh storage/models/clip/pytorch_model.bin
ls -lh storage/models/vision/model.safetensors
git lfs ls-files
git lfs fsck
```

| Local model folder | Model | Weight file | Approx. original size |
|---|---|---|---|
| `storage/models/text/` | sentence-transformers/all-MiniLM-L6-v2 | `model.safetensors` | 87 MiB |
| `storage/models/clip/` | openai/clip-vit-base-patch32 | `pytorch_model.bin` | 577 MiB |
| `storage/models/writer/` | Qwen/Qwen2.5-0.5B-Instruct | `model.safetensors` | 942 MiB |
| `storage/models/vision/` | HuggingFaceTB/SmolVLM-500M-Instruct | `model.safetensors` | 968 MiB |

The model configuration, tokeniser and processor files must also remain in the corresponding directories. A file of only about 130 bytes containing `version https://git-lfs.github.com/spec/v1` is a pointer, not a model or index. Run `git lfs pull` if published binary resources are missing. In `git lfs ls-files`, `*` denotes a full object in the working tree and `-` a pointer.

**If everything is ready, skip Section 7 entirely.** Reusing the existing prepared V4 index is faster and avoids repeating the caption-generation stage.

## 7. Prepare missing resources if necessary

Use this section only for an incomplete checkout, a source-only installation or a genuine recovery operation. First try to recover the published LFS files using `git lfs pull`.

### 7.1 Missing manual

The original PDF must be placed at the exact relative path:

```text
manuals/98383809_0515_KPL, KWM_SI_GB_Internet.pdf
```

The corpus directory is derived from the PDF's content hash. A different PDF (even if renamed to the same filename) may not match the existing index. Restore the original manual rather than substituting a different document. Use an authorised copy of the manufacturer manual.

### 7.2 Fresh preparation or missing models and indexes

**Terminal:** macOS Terminal or Ubuntu/WSL; project directory; active `chambal-rag` / `.venv`; Streamlit stopped.

Apply the memory settings in Section 8 before preparation, particularly on an 8 GB device. With a stable internet connection:

```bash
python prepare.py --download --enhance
```

On macOS, the following alternative prevents idle sleep during preparation:

```bash
caffeinate -i python prepare.py --download --enhance
```

Run one command, not both. The `--download` flag explicitly permits retrieving missing model weights from public Hugging Face repositories. Model inference itself does not call a hosted inference API. Preparation extracts PDF text/OCR, renders pages, generates or reuses captions, builds retrieval embeddings and publishes the V4 structured evidence index. The existing implementation saves progress and retains previous published generations.

Preparation can be lengthy on CPU or memory-constrained hardware. Keep the Mac plugged in with its lid open. If interrupted, rerun the same command to reuse completed checkpoints. Do not delete the `storage/` folder.

If a model has a `ready.txt` marker but missing/corrupt weights, the downloader may skip it. Recover the published files with Git LFS first. If unavailable, back up the affected model directory outside the project, remove that incomplete directory from the active location by moving it (not by deleting all storage), and rerun the preparation command above. New downloads may use newer upstream model revisions, so preserve the original model revisions and evaluation records for reproducibility.

### 7.3 Incremental V3-to-V4 upgrade only

If the existing preparation is complete but uses the older `enhanced-v3` schema, upgrade without regenerating all captions:

**Terminal:** same project directory and active environment; app stopped.

```bash
python prepare.py --upgrade-v4
```

Do not use this as the first preparation command when no indexes exist. Do not combine `--upgrade-v4` with `--download`, `--enhance` or other caption-rebuild flags. V4.1 already uses the `enhanced-v4` schema.

Finally, verify again:

```bash
python prepare.py --status
```

## 8. Memory optimisation and launch Streamlit locally

### 8.1 Recommended local runtime settings

**Terminal:** standalone macOS Terminal or Ubuntu/WSL; project directory; active `chambal-rag` / `.venv`.

```bash
export RAG_DEVICE=auto
export RAG_IMAGE_EDGE=700
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2
export TOKENIZERS_PARALLELISM=false
export PYTORCH_ENABLE_MPS_FALLBACK=1
export RAG_CLOUD_MODE=0
```

These optional settings are intended to reduce resource pressure. They must be set in the same Terminal that launches the application. They normally remain set in that shell until it is closed. Reapply them in a new Terminal. Lower image resolution can affect diagram and table recognition; it is not a guarantee against memory errors. Keep the same settings for a comparable experimental evaluation.

`RAG_DEVICE=auto` uses Apple Metal when available, otherwise CPU. If Metal errors occur, stop the app and set `RAG_DEVICE=cpu` in the same Terminal before restarting. CPU inference may be slower and can use more memory (the current implementation uses FP32 on CPU and FP16 on MPS).

### 8.2 Launch the application

**Terminal:** same project directory and active environment.

```bash
python -m streamlit run app.py --server.fileWatcherType none
```

Open the URL printed in Terminal (normally [http://localhost:8501](http://localhost:8501)). Keep the Terminal running while using the application. The watcher flag avoids the Streamlit/PyTorch file-watcher conflict observed during development.

If the port is occupied, stop the other application or choose a different port:

```bash
python -m streamlit run app.py --server.fileWatcherType none --server.port 8502
```

Open `http://localhost:8502` for that session.

### 8.3 Stop and reopen later

Press **Control+C** in the Terminal running Streamlit. Close the browser tab if no longer needed. For subsequent sessions, navigate to the existing project directory, activate `chambal-rag` (or the `.venv`), reapply the recommended settings if starting a new shell, and rerun the launch command. There is no need to clone, install dependencies or prepare resources every time.

## 9. How to use the RAG assistant

The following steps apply to both the hosted application and the local application.

1. Open the application in the browser.
2. In the left sidebar under **Workspace**, select **System setup** to verify model and index availability on your first visit.
3. Select **RAG assistant** from the sidebar.
4. Under **Retrieval approach**, select M1, M2, M3 or M4. M4 is selected by default. On Cloud, start with M1 or M2.
5. Choose a question under **Try a question**, or type your own in **Your question**. If the text box is not empty, the typed question takes priority over the selected example.
6. Click **Find answer using M1/M2/M3/M4** (the label changes according to your selection). Submit only one query at a time.
7. Inspect the generated answer, any safety warning, the requested and executed approaches, detected question category and response time.
8. Expand **Retrieval and evidence details** to see how the answer was produced. Open **Inference and verification trace** if available to inspect the automated checks.
9. Expand a cited original page to inspect the manufacturer's source and use **Download full-resolution page** if needed. A retrieved page is not automatically a verified citation.
10. Ask another question or use **Clear conversation** to remove previous displayed responses. The chat history is a display of individual questions and answers, not a guarantee of conversational follow-up understanding.

In Cloud mode a fresh isolated inference worker is created for each submitted question, and the worker exits before the result is displayed and another query can run. Its process memory is reclaimed without rebooting the whole app. The interface may still retain displayed evidence and session data. This isolation addresses accumulated model memory but cannot eliminate a single query's peak memory requirement.

## 10. Guide to the six workspace sections

### 10.1 RAG assistant

The primary interactive workspace for answering manual-specific questions.

| Approach | What it does | Best suited to |
|---|---|---|
| **M1 – Text only** | Retrieves layout-aware native text/OCR, using MiniLM semantic and lexical matching and structured printed-code records. Uses text generation and evidence checks. | Maintenance instructions, definitions, service intervals and other text questions |
| **M2 – Text and captions** | Extends text retrieval with prepared image captions, geometry and spatial OCR annotations. No query-time vision model inference. | Text queries and diagrams that are sufficiently described by indexed annotations |
| **M3 – Page images** | Ranks pages using CLIP and additional metadata/text evidence, processes relevant images with SmolVLM and uses structured table/legend and OCR support. | Exploded views, component locations, visual diagrams and table entries |
| **M4 – Automatic routing** | Classifies the question and selects M2 for text or M3 for diagram/table questions. Reports both the requested and executed approach. | Users who do not know which approach to select |

The models used are MiniLM (text embeddings), CLIP (image embeddings), Qwen (text generation and verification) and SmolVLM (captions and visual inference). All models operate locally within the selected inference environment. The enhanced approaches are not exact replicas of the original industrial pilot designs.

### 10.2 Manual and dataset

- Preview any page from the 66-page Grundfos manual using **Preview page**, then open **View original sheet**.
- Download individual original-page images.
- Browse the 150-question reference dataset: 83 text, 45 diagram and 22 table questions.
- Filter by **Question category** or use **Search questions or answers**.

### 10.3 Original problem analysis

Displays the supplied industrial pilot comparison, question mix, weighted accuracy, estimated monthly query costs in INR and sensitivity to misrouting diagram questions. The charts and calculations represent the original case-study assumptions (including the 55% text, 30% diagram and 15% table mix), **not the measured results of the local V4.1 experiment**.

### 10.4 Actual RAG evaluation

Displays measured experimental results for the matching code, index and dataset version. For the completed experiment, choose **Approaches → All**, **Questions per approach → 30**, and **Results scope → Selected sample** to isolate the 120 comparable records (30 questions × four approaches). The 30-question sample contains ten questions of each category. Do not use **All saved questions** to compare approaches when additional records from earlier interrupted runs are present.

Inspect accuracy, response time, answer outcomes, failure categories, source/citation hits, the M4 routing confusion matrix, individual answers and inference traces. Download the selected `evaluation_results.csv`, `error_analysis.csv`, `diagnostics.jsonl` and ungraded `human_review.csv` worksheet where available. Automatic grades are provisional and uncertain or flagged records need manual review.

Live **Start or resume evaluation** is available locally but disabled in Cloud mode. Saved results appear only if matching result/checkpoint files are available in the deployment; a fresh clone may not contain them because generated `results/` files are ignored by default. This does not prevent normal question answering. Do not start another evaluation merely to view results.

### 10.5 Recommendation and risk controls

Explains the project recommendations, differences between the supplied pilot and enhanced local implementation, OCR and visual limitations, source verification, abstention, human review and industrial safety considerations. Use these guidelines when interpreting answers; the RAG assistant is not a replacement for the original manual or authorised service personnel.

### 10.6 System setup

Shows the assistant's preparation status, free disk space, runtime settings, model roles and readiness, OCR/caption/spatial checkpoint counts, published index generation and caption quality audit. It also provides local recovery and test commands. This is a status and guidance workspace, not an automatic repair of the hosted server.

The Cloud patch reports whether memory isolation is enabled. A ready marker is not proof that model inference will succeed. If a model or index is missing, follow Sections 6–7 on a local installation, or contact the deployment owner for hosted recovery. Some existing setup guidance refers to 15- and 150-question evaluations; the final reported experimental sample is 30 per approach.

## 11. Sample questions for M1, M2, M3 and M4

These are basic demonstration questions previously used with the project. They help check the different inference paths; they are not a new independent evaluation dataset. Actual outputs may vary, and the system may abstain if evidence is insufficient.

| Approach | Question to enter | Expected reference answer | Expected manual page(s) |
|---|---|---|---|
| M1 | How frequently should pumps running under normal operating conditions be inspected? | Twice a year. | 15 |
| M2 | How many large circular terminal connections are shown in Figure 14? | Three. | 11 |
| M3 | What is the component position number of the wear ring in the KPL 500 exploded-view diagram? | 46. | 61 (diagram), 58 (component reference) |
| M4 – text | How frequently should pumps running under normal operating conditions be inspected? | Twice a year; text classification, executed M2. | 15 |
| M4 – table | What is the oil quantity for a DN 900 KWM pump? | 17 litres; table classification, expected executed M3. | 16 |

The last question may be particularly memory-intensive on the hosted app. Prefer local execution for M3 and M4 table/diagram demonstrations.

## 12. Troubleshooting local installation and execution

The following problems include issues encountered during development and deployment, along with preventive guidance for other common installation failures. Start with the relevant fix; do not reinstall everything or delete prepared resources unnecessarily.

Unless a row specifies otherwise, all diagnostic and recovery commands in this section should be run in **standalone macOS Terminal or Ubuntu/WSL, `Chambal_Multimodal_RAG` directory, active `chambal-rag` / `.venv`, with Streamlit stopped**.

### 12.1 Environment, dependency and system tool errors

| Problem or message | Likely reason | Solution |
|---|---|---|
| `conda: command not found` / `CondaError: Run 'conda init' before 'conda activate'` | Conda is not installed or shell initialisation is incomplete. | Follow Section 3.2, initialise the correct shell, reopen Terminal and activate `chambal-rag`. |
| `EnvironmentNameNotFound` | The named environment has not been created or a different name was used. | Run `conda env list` and activate the correct environment; create `chambal-rag` with Python 3.11 only if absent. |
| `source: no such file or directory: .venv/bin/activate` | The venv does not exist, or Terminal is in the wrong directory. | Use `pwd` and `ls -la`; follow Section 5 if choosing venv, or use Conda instead. |
| `externally-managed-environment` or permission errors from pip | Installation is targeting system Python rather than the dedicated environment. | Activate the project environment and use `python -m pip`; do not use `sudo pip` or `--break-system-packages`. |
| `ModuleNotFoundError` (torch, streamlit, transformers, etc.) | Dependencies were not installed in the interpreter running the application. | Check `which python` and `python -m pip --version`; install `requirements.txt` in the same active environment. |
| `No matching distribution found for torch==2.6.0` | Python version, architecture or package index does not match the pinned PyTorch wheel. | Use Python 3.11 and the appropriate native architecture. Check the configured package index and compatible wheel tags. Keep torchvision 0.21.0 paired with torch 2.6.0; do not blindly upgrade to the newest torch release. |
| `numpy.core.multiarray failed to import`, `_ARRAY_API not found`, or a NumPy/PyArrow import error | Binary packages were installed against incompatible NumPy versions. | Restore the supplied pins using the command below. This project's validated pairing is NumPy 1.26.4 with PyArrow 19.0.1. |
| Homebrew requests compilation of LLVM, Rust, Python or many dependencies; Tier 3 warning | Older macOS versions or missing binary bottles can trigger source builds. | Cancel an unnecessary build with Control+C. Use the official precompiled Git LFS binary or Conda alternatives in Section 3 rather than upgrading the whole Mac. |
| `git: 'lfs' is not a git command` | Git LFS is not installed, installation was interrupted, or the binary is not on PATH. | Complete Git LFS installation and run `git lfs version`, then `git lfs install` and `git lfs pull`. |
| Tesseract missing / `FileNotFoundError: tesseract` | Tesseract is an external executable, not provided by pip. | Install it using Section 3, check `tesseract --version` and ensure `eng` is listed under `tesseract --list-langs`. |

For the NumPy/PyArrow compatibility problem, use the following only in the dedicated project environment:

```bash
python -m pip install --force-reinstall "numpy==1.26.4" "pyarrow==19.0.1"
python -m pip check
python -c "import numpy, pyarrow; print(numpy.__version__, pyarrow.__version__)"
```

For Python and package-index diagnosis:

```bash
python --version
python -m pip --version
python -c "import sys, platform; print(sys.executable); print(platform.machine())"
python -m pip config debug
```

If sharing diagnostic output, redact any private credentials or tokens appearing in package-index configuration.

### 12.2 Repository, model and index errors

| Problem or message | Likely reason | Solution |
|---|---|---|
| `destination path ... already exists` | Cloning again into a folder that already contains the project. | Use the existing folder and update it as in Section 4.2, or choose a new parent folder. |
| `fatal: not a git repository` / `can't open file 'prepare.py'` / `File does not exist: app.py` | Wrong working directory or an extracted ZIP rather than a Git clone. | Open the correct project root. Use a proper clone when Git operations are required. |
| Git LFS download failure, quota or authentication error | Network failure, lack of repository access or exhausted LFS bandwidth allowance. | Confirm repository access, check connectivity and retry `git lfs pull`. If the owner has exhausted the LFS quota, contact the owner; alternatively prepare a source-only installation using Section 7. |
| Large weights are tiny text files / `SafetensorError` / invalid model or NPZ file | LFS pointers or incomplete/corrupt binary files. | Retrieve actual objects using `git lfs pull` and check file sizes. Run `git lfs fsck` to inspect local LFS objects. Do not edit pointer files by hand. |
| `Manual missing. Restore ... in manuals/` | Missing source PDF or wrong filename. | Restore the original PDF under the exact path in Section 7.1. |
| `RuntimeError: Indexes are missing. Open System setup or run python prepare.py.` | The corpus's `current.txt` or prepared resources are absent, or the manual differs. | Check `python prepare.py --status`, retrieve published resources via Git LFS and verify the manual. Prepare only if resources genuinely cannot be recovered. |
| `V4 structured evidence has not been published` / schema mismatch | Older or incomplete preparation. | If V3 is complete, use `python prepare.py --upgrade-v4`; otherwise follow the fresh preparation procedure. |
| `OSError: Error no file named pytorch_model.bin, model.safetensors, ... found in directory .../storage/models/writer` | Model configuration exists but the Qwen weights are missing. | Check all four weight paths in Section 6, run `git lfs pull`, and check `ready.txt` if downloading from scratch. Use the same recovery process for CLIP or SmolVLM. |
| Model download interrupted or `Incomplete weights` | Public model download was incomplete. | Check free disk space and internet access. Restore original LFS resources if available; otherwise rerun `python prepare.py --download --enhance` as described in Section 7. |
| `Another process is already working on this operation` | A preparation or evaluation process holds the exclusive lock. | Stop the other operation safely with Control+C and confirm it has exited before restarting. Do not delete checkpoints or lock files while a process is active. |

### 12.3 Streamlit, runtime and answer-generation problems

| Problem or message | Likely reason | Solution |
|---|---|---|
| `RuntimeError: no running event loop` / `torch.classes` watcher messages | Streamlit's file watcher may inspect PyTorch internals. | Launch with `python -m streamlit run app.py --server.fileWatcherType none`. Check the full traceback if the error persists. |
| `Metal is unavailable`, unsupported MPS operation, or MPS out of memory | The requested GPU device is unavailable or lacks sufficient resources. | Use `RAG_DEVICE=auto` or stop the app and set `RAG_DEVICE=cpu`; use the MPS fallback setting where appropriate. |
| Mac slows, memory pressure becomes yellow/red, or app hangs | Python, models, browser tabs, VS Code or other applications compete for memory and swap. | Close unnecessary apps, use the Section 8 settings, run one query at a time and inspect Activity Monitor. Stop the app before CLI evaluation. Avoid killing unknown system processes. |
| `Using a slow image processor as use_fast is unset ...` | Transformers is using the saved slow image processor; a warning about future defaults. | Not a fatal error by itself. No need to change the processor or Transformers version just for this warning. If the app crashes afterwards, check resource use and the actual error. |
| `Sliding Window Attention is enabled but not implemented for eager` | Model/backend compatibility warning for the configured attention implementation. | The warning alone does not mean inference failed. Continue if the answer completes; inspect source evidence and logs if it does not. |
| Tokeniser parallelism / greedy generation warnings | Library warnings about parallelism or unused sampling options. | Use `TOKENIZERS_PARALLELISM=false`; keep the supplied generation configuration. Do not change the inference algorithm merely to silence a warning. |
| Browser cannot open localhost / port in use | Streamlit has stopped, bound to another port, or another process already uses 8501. | Inspect Terminal, use the printed URL, or start on port 8502 as in Section 8.2. |
| First response is slow | Models and indexes must be loaded from disk; visual inference and verification are expensive. | Allow the current request to complete, avoid repeated clicks and try a short text question first. |
| `Insufficient evidence in the retrieved manual pages` or wrong citation | Retrieval, OCR, captions, vision inference or verification could not establish a grounded answer. | Ask a more specific question with model, figure or component details and inspect original pages. Do not treat abstention as an installation failure. |
| Test skipped because Tesseract did not recover label `523` | The local OCR engine could not identify the label at the required confidence threshold. | Review the skip reason; safe abstention is expected in this case. A skipped test is not a passed test, but is not an unexpected failure. |
| Evaluation becomes slow or is interrupted | Model inference, memory pressure, CPU fallback or system sleep. | Keep the device plugged in with the lid open, use `caffeinate -i` on macOS, and resume the same evaluation command. Preserve code, index and runtime settings. |

Check memory and disk usage if necessary. **Terminal:** same project directory and environment; app stopped for the Python command.

```bash
du -sh storage
python -c "from src.models import device; print(device())"
```

On macOS, use Activity Monitor → Memory to inspect memory pressure and swap. `caffeinate -i` prevents idle sleep; it does not guarantee execution with the laptop lid closed.

## 13. Troubleshooting the hosted Streamlit application

Hosted URL: [Chambal Multimodal RAG](https://chambalmultimodalrag-fvxzjw9csessgtvbnwq6sq.streamlit.app/).

### 13.1 Known hosting limitation: M3 and M4

> [!WARNING]
> **M3 and M4 may encounter memory-limit errors on Streamlit Community Cloud.** M4 is affected when it routes diagram or table questions to M3. The CPU-based visual pipeline may need substantial RAM for model weights, image tensors, retrieval and generation. The free hosting environment has limited resources. Downloading and running the project locally is recommended for the full multimodal experience.

During deployment testing, M1, M2 and M3 completed individually, and M4's text route to M2 also completed. Some subsequent visual queries crashed the hosted app, including a table question routed from M4. Successful inference workers were observed exiting normally before the next request started. Reducing image size and CPU thread counts did not eliminate the observed visual-route crash. The evidence is consistent with a peak-memory or other hosting resource limitation, but the exact cause of every server crash was not conclusively established from the logs.

The current Cloud implementation isolates each question in a separate worker process, prevents simultaneous workers, waits for the worker to exit before showing the answer and reclaims worker memory on termination. It cannot make a resource-intensive individual query fit into the hosting quota, or guarantee that the main Streamlit process releases all interface resources. Local inference retains at most one model in its backend cache at a time.

### 13.2 For visitors: no installation required

| Hosted problem | Reason | What to do |
|---|---|---|
| App sleeping or slow to open | Cold start, server initialisation, large Git LFS checkout or dependency setup. Initial startup was observed to take several minutes. | Wake the app if prompted. Allow startup to complete rather than repeatedly refreshing. If it remains unavailable, notify the owner or use the local installation. |
| App loads, but first question takes time | Model initialisation and CPU inference. | Start with a short M1 question from Section 11. Submit one question at a time. |
| App crashes on M3 or M4 table/diagram question | Likely visual-inference resource pressure on the shared host. | Do not keep resubmitting the same heavy query. Use M1/M2 for text or caption-based questions; use the local app for M3/M4. |
| Browser reload does not recover the app | Refreshing the browser is not equivalent to restarting the remote Python server. | Notify the app owner if it remains down; only an authorised owner can manage/reboot the deployment. |
| `Indexes are missing` | The hosted checkout lacks the prepared corpus/index files, or deployment is incomplete. | Notify the owner. A visitor cannot repair the server by running Terminal commands on their own computer. |
| Missing `model.safetensors` / `pytorch_model.bin` | Model weights have not reached the deployed checkout, or LFS transfer is incomplete. | Notify the owner; try again after a successful deployment or use local execution. |
| No measured results / evaluation disabled | Batch evaluation is disabled in Cloud mode, or matching saved results have not been uploaded. | Run the evaluation workspace locally if needed; this does not affect ordinary queries. |

### 13.3 For the deployment owner: recover or redeploy

These are optional **owner-only** procedures, not steps required of normal visitors. Use [Streamlit Community Cloud](https://share.streamlit.io/) in a browser and the existing GitHub repository. Keep local working files and results unchanged.

- Verify the deployed repository, branch and main file (`app.py`). Check **Manage app** and its logs for the full exception, resource-limit message or failed LFS transfer.
- If the app stops responding, use the dashboard's app menu → **Reboot**. Rebooting interrupts active sessions and may clear their history. A fresh server does not guarantee that the same heavy query will succeed.
- A dependency error such as `No matching distribution found for torch==2.6.0` may indicate a newer Python interpreter. Use **Python 3.11** in the advanced deployment settings. If already deployed with the wrong version, Streamlit requires deleting and redeploying the *cloud app* to change Python, not deleting the GitHub repository. Preserve settings and any hosted-only data first; reusing the same public URL may depend on the platform's availability rules.
- Check `requirements.txt` for Python packages and `packages.txt` for the Linux dependency `tesseract-ocr` (English OCR language data must be available). Keep the pinned dependency versions rather than randomly changing the working local installation.
- Verify all four weights and the active index files on the deployed branch. Git LFS installation/tracking on a developer's Mac does not by itself confirm the objects were uploaded to GitHub or retrieved by Cloud. Check upload completion, LFS quota and the deployment logs before rebooting. Do not rebuild all captions on the low-memory server simply because a file is missing.
- If logs report a worker exited with code `0`, that worker finished. An exit code of `-9` or `137` can indicate a killed process; investigate memory limits and the full logs. A slow-image-processor warning by itself is not a diagnosis.

#### Optional Cloud memory settings

The owner can set these top-level entries in **Settings → Secrets** (TOML) and reboot the app. Merge them with existing settings rather than overwriting unrelated entries. These are runtime settings, not API keys.

```toml
RAG_CLOUD_MODE = "1"
RAG_DEVICE = "cpu"
RAG_IMAGE_EDGE = "700"
OMP_NUM_THREADS = "1"
MKL_NUM_THREADS = "1"
OPENBLAS_NUM_THREADS = "1"
TOKENIZERS_PARALLELISM = "false"
```

Verify the runtime settings and enabled isolation in **System setup**. These settings were tried during deployment testing; they may reduce resource use but did not guarantee successful visual inference. No further change to model precision or inference algorithms is required for the documented local workflow. For a stable full multimodal hosted service, a server with more memory may be necessary.

## 14. Optional testing and evaluation commands

These are not necessary for simply opening and using the assistant. The completed experiment used **30 questions per approach (120 records)** selected from the full 150-question dataset. Do not run a new 600-record evaluation unless specifically required.

**Terminal:** standalone macOS Terminal or Ubuntu/WSL; `Chambal_Multimodal_RAG` directory; active `chambal-rag` / `.venv`; Streamlit stopped. Use the same memory/runtime configuration as the existing evaluation if resuming it.

Run regression tests:

```bash
python -m unittest discover -s tests -v
```

The local Cloud-patch verification ran 31 tests: 30 passed, one OCR confidence-related test was skipped, and none failed. The worker error, killed-worker and timeout tests intentionally simulate failures to test recovery. These tests are not a guarantee of successful live Cloud inference.

Test an individual question without Streamlit:

```bash
python ask.py M1 "How frequently should pumps running under normal operating conditions be inspected?"
```

If a new evaluation is explicitly needed, run this (may take considerable time):

```bash
python evaluate.py --approach all --limit 30
```

On macOS, use `caffeinate -i python evaluate.py --approach all --limit 30` instead if needed. Run one evaluation command at a time. To resume an interrupted run, keep the same code, index, dataset, settings and command. Completed records are checkpointed, and a currently unfinished question may be repeated. Exports and checkpoints are under `results/<run-id>/`. The selected sample and all saved records can differ due to earlier runs.

For notebooks, launch the following in the same project environment:

```bash
python -m jupyter lab
```

Open the notebooks under `notebooks/` individually. Notebook 06 loads saved results by default; live evaluation is optional. Avoid running notebook inference and Streamlit/CLI inference simultaneously on a memory-constrained computer.

## 15. Project directory structure

```text
Chambal_Multimodal_RAG/
├── README.md                          # This guide
├── app.py                             # Streamlit interface
├── cloud_runtime.py                   # Cloud-only inference process isolation
├── ask.py                             # Command-line question answering
├── prepare.py                         # Resumable model and index preparation
├── evaluate.py                        # Command-line evaluation
├── requirements.txt                   # Pinned Python dependencies
├── packages.txt                       # Linux system dependency for Cloud
├── .gitattributes                     # Git LFS rules
├── .gitignore
├── .streamlit/
│   └── config.toml
├── src/                               # Original RAG backend
│   ├── analysis.py
│   ├── assistant.py
│   ├── config.py
│   ├── evaluation.py
│   ├── index.py
│   ├── manual.py
│   └── models.py
├── manuals/
│   └── 98383809_0515_KPL, KWM_SI_GB_Internet.pdf
├── dataset/
│   └── evaluation_dataset.csv
├── storage/                           # Prepared resources; large files use LFS
│   ├── models/
│   │   ├── text/
│   │   ├── clip/
│   │   ├── writer/
│   │   └── vision/
│   └── v1-<manual-hash>/
│       ├── current.txt
│       ├── pages/
│       ├── native/
│       ├── ocr/
│       ├── captions/
│       ├── captions_v2/
│       ├── captions_v3/
│       ├── spatial_v4/
│       └── indexes/<active-generation>/
├── notebooks/                         # Six experiment notebooks
├── documentation/
│   └── recommendation.md
├── tests/
│   ├── test_v41.py
│   └── test_cloud_runtime.py
└── results/<run-id>/                   # Local checkpoints and measured exports
```

The layout above shows the intended working project after preparation and the Cloud patch; a source-only checkout may omit generated or unpublished resources. Keep the existing directories and filenames intact. The manual determines the corpus hash, and `current.txt` identifies the active generation. Do not hard-code a different index generation or move model directories.

## 16. Safety, limitations and useful references

- The assistant is an academic prototype, not a certified industrial maintenance system. Inspect cited manual pages and consult qualified service personnel before acting on technical or safety-critical answers.
- OCR, captions, compact models, routing and automated grading can be wrong; abstention is intentional when evidence is insufficient.
- The supplied industrial pilot figures are distinct from the measured 30-question-per-approach local experiment. Changes to models, settings or index data can change the results.
- Model availability and memory depend on the user's device and hosting environment. Cloud process isolation reduces accumulated worker memory, not peak inference requirements.
- Respect the licences and redistribution permissions of the original manual, the model weights and all third-party resources. Do not commit personal credentials, environment secrets or unrelated private files.

**Useful links:**

- [GitHub repository](https://github.com/Indianworldruler/Chambal_Multimodal_RAG.git)
- [Hosted Streamlit application](https://chambalmultimodalrag-fvxzjw9csessgtvbnwq6sq.streamlit.app/)
- [Miniconda installation](https://www.anaconda.com/docs/getting-started/miniconda/install)
- [Git LFS installation guide](https://docs.github.com/en/repositories/working-with-files/managing-large-files/installing-git-large-file-storage) · [Git LFS archives](https://docs.github.com/en/repositories/managing-your-repositorys-settings-and-features/managing-repository-settings/managing-git-lfs-objects-in-archives-of-your-repository)
- [Tesseract OCR installation](https://tesseract-ocr.github.io/tessdoc/Installation.html)
- [Streamlit Cloud resource limits](https://docs.streamlit.io/knowledge-base/deploy/resource-limits) · [Reboot an app](https://docs.streamlit.io/deploy/streamlit-community-cloud/manage-your-app/reboot-your-app) · [Change the deployment Python version](https://docs.streamlit.io/deploy/streamlit-community-cloud/manage-your-app/upgrade-python) · [Cloud secrets](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/secrets-management)

---

**Recommended workflow:** Clone with Git LFS → activate Python 3.11 environment → install pinned dependencies → verify prepared resources → prepare only if necessary → launch Streamlit → select an approach → ask a question → verify the answer against the manual.
