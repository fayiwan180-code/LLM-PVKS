# LLM-PVKS

LLM-PVKS extracts structured device records from perovskite solar cell papers and uses the literature to answer technical questions. The extraction pipeline coordinates agents for study scope, materials and fabrication, and photovoltaic performance. The QA system combines a LoRA-adapted Qwen model with BM25 retrieval, dense retrieval and cross-encoder reranking.

## Code structure

| Module | Purpose |
| --- | --- |
| [pvks/extraction](pvks/extraction/) | Clean text, extract and merge device records, repair JSON and evaluate fields against reference measurements |
| [pvks/training](pvks/training/) | Pair source texts with extracted records and fine-tune a LoRA adapter |
| [pvks/qa](pvks/qa/) | Retrieve evidence, rewrite follow-up questions and manage interactive conversations |

## Installation

Use Python 3.11 and run the commands below from the repository root. Local training requires a CUDA-compatible PyTorch environment with BF16 and bitsandbytes support.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows PowerShell, activate the environment with `.\.venv\Scripts\Activate.ps1`.

## 1. Extract device records

Copy [`.env.example`](.env.example) to `.env` and set `LLM_API_KEY`, `LLM_BASE_URL` and `LLM_MODEL` for an OpenAI-compatible provider. Extraction sends paper text to that provider and may incur charges.

Place your text chunks in `data/papers_chunks/chunks.json`. Use a JSON array with a consistent source filename and a numeric chunk ID for each segment. The following example uses synthetic text.

```json
[
  {
    "chunk_id": 0,
    "metadata": {"source": "example.md"},
    "text": "The inverted cell used an ITO/NiOx/perovskite/PCBM/Ag stack."
  },
  {
    "chunk_id": 1,
    "metadata": {"source": "example.md"},
    "text": "The champion cell reached a power conversion efficiency of 20.0%."
  }
]
```

```bash
python -m pvks.extraction.pipeline
```

The pipeline groups chunks by source, orders them by ID and writes one record per paper to `results/extracted.jsonl`. Each record includes the source filename, individual agent outputs, a merged result and any extraction errors.

For optional cleaning and reference-based evaluation, see `python -m pvks.extraction.preprocess --help` and `python -m pvks.extraction.evaluate --help`. Evaluation requires a filename-to-DOI mapping and a device database with the columns defined in [evaluate.py](pvks/extraction/evaluate.py).

## 2. Fine-tune the model

Place the Qwen2.5-14B-Instruct model in `models/Qwen2.5-14B-Instruct/`. Keep the source filenames identical across the chunk file and extraction results.

```bash
python -m pvks.training.prepare
python -m pvks.training.finetune
```

The preparation step writes training and validation pairs under `data_sft/`. Training saves the final adapter to `lora_output/final_adapter/`.

## 3. Ask questions

Place the embedding model in `models/bge-m3/` and the reranker in `models/bge-reranker-v2-m3/`. Use the same paper corpus and the trained adapter.

```bash
python -m pvks.qa.cli
```

Use `--rebuild-index` after changing the corpus or encoder. In the interactive session, `/clear` resets conversation memory, `/save` saves the conversation locally and `/quit` exits.

## Data and models

The corpus, reference database, model weights, adapters and retrieval indices are external inputs or generated artifacts. Obtain source materials and models under their respective access terms.
