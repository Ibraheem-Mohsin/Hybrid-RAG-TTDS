# Hybrid RAG: University Handbook Assistant

A complete educational **Hybrid Retrieval-Augmented Generation** implementation.
It combines a BM25 keyword index with a dense semantic vector index, fuses their
rankings, and supplies the retrieved excerpts to the OpenAI Responses API.
Answers include source labels that can be checked against the original documents.

The repository includes a CLI, an interactive Streamlit demo, ten documents,
labeled evaluation questions, automated tests and saved demonstration results.
Generated answers use an OpenAI API key. Indexing, retrieval, evaluation and the
extractive preview run locally without one. No local chat model is needed.

## What makes this Hybrid RAG?

The retrieval step combines **two different search methods on the same chunks**:

| Method | Representation | Scoring | Useful example |
| --- | --- | --- | --- |
| Keyword | BM25 inverted index | Term frequency, rarity and length normalization | `LIB-204`, `CS-301` |
| Semantic | MiniLM sentence embeddings | Cosine similarity of normalized vectors | “My computer broke; can I borrow a device?” |
| Hybrid | Two ranked candidate lists | Weighted Reciprocal Rank Fusion (RRF) | Questions mixing identifiers and paraphrases |

The semantic branch uses a pretrained neural sentence-transformer. 

```mermaid
flowchart TD
    A[Ten local handbook documents] --> B[Normalize text and split at headings]
    B --> C[Overlapping tokenizer-aware chunks plus source metadata]
    C --> D[BM25 inverted index]
    C --> E[MiniLM embeddings and dense vector matrix]
    Q[User question] --> F[Keyword tokenization]
    Q --> G[MiniLM query embedding]
    F --> D
    G --> E
    D --> H[Weighted Reciprocal Rank Fusion]
    E --> H
    H --> I[Top-k excerpts and relevance gate]
    I --> J[Grounded prompt with source labels]
    J --> K[OpenAI Responses API]
    K --> L[Answer plus inspectable evidence]
```

## Document collection

`data/documents/` contains ten original, **Northbridge University**
handbook documents: rules about registration, library, financial aid, assessment, IT,
accessibility, housing, academic integrity, fees and a machine learning course.

This controlled collection makes retrieval and answer checking straightforward.
It includes exact policy identifiers, paraphrasable explanations, and questions
requiring more than one document. For example, a student may withdraw in week
six, but the separate refund policy provides no tuition refund after week four.

## Prerequisites and dependencies

- **Python 3.11–3.12**; Python 3.12 is the tested version.
- Internet access on first setup for Python packages and model downloads.
- For generated answers: an **OpenAI API key**, API credits and internet access.
  The default model is `gpt-6-luna`; select another Responses-compatible model
  available to your project with `--model` or `OPENAI_MODEL`.
- The MiniLM embedding model runs on the CPU and is downloaded on first use.
  Document processing and search stay local; the chat model runs through the API.

The Python dependencies are listed with pinned versions in `requirements.txt`
and declared identically in `pyproject.toml`: NumPy 1.26.4, Sentence Transformers 5.7.0, Transformers 4.57.6, SciPy 1.17.1, scikit-learn 1.8.0, Streamlit 1.67.0
and python-dotenv 1.2.2,
plus pytest 8.4.2 for the tests. `tests/test_requirements.py` checks that the two
files agree. PyTorch is explicitly pinned to 2.2.2 for Intel macOS compatibility.
BM25 is implemented in the repository so its formula and persisted postings are
easy to inspect. Python's standard library handles the authenticated API request,
so a separate OpenAI SDK dependency is unnecessary.

The dependency pins retain **Torch 2.2.2 for Intel macOS** and use the
requested **Transformers 4.57.6**, with **Sentence Transformers 5.7.0**.
Hugging Face Hub is pinned to **0.36.2** because Transformers 4.57.6 requires
Hub below 1.0. Sentence Transformers 6.3.0 requires Transformers 5.x, so 5.7.0
is used for this 4.57 setup. **Streamlit 1.67.0**, packaging 26.1 and
python-dotenv 1.2.2 remain unchanged.

Two compatibility pins are essential: **NumPy 1.26.4**, because the Torch 2.2.2
NumPy bridge fails with NumPy 2, and **PyArrow 25.0.1**, because PyArrow 26 requires
NumPy 2 even though this conditional requirement is absent from its package
metadata. SciPy 1.17.1 and scikit-learn 1.8.0 support NumPy 1.26.4. Use Python
3.11 or 3.12.

This combination was checked on Python 3.12 / Intel macOS with real MiniLM
indexing and retrieval, mocked API generation, and Streamlit app startup and
question submission. No paid API requests were made. Earlier saved verification
artifacts describe the previous dependency versions.

Sources: [Transformers 4.57.6 requirements](https://pypi.org/pypi/transformers/4.57.6/json),
[Sentence Transformers 5.7.0 requirements](https://pypi.org/pypi/sentence-transformers/5.7.0/json),
[Streamlit 1.67.0 requirements](https://pypi.org/pypi/streamlit/1.67.0/json), and
[PyArrow's NumPy compatibility boundary](https://github.com/apache/arrow/issues/53954).

## Setup

Run these commands **from the repository root**:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

On Windows, use `py -3.12 -m venv .venv` and activate with
`.venv\Scripts\Activate.ps1` in PowerShell. Python 3.11 can also be used
instead of 3.12. Keep the virtual environment outside version control.

### 1. Process documents and build both indexes

```bash
python -m hybrid_rag index
python -m hybrid_rag inspect
```

The first command reads UTF-8 `.md` and `.txt` files recursively, normalizes
Unicode and whitespace, splits at Markdown headings, creates overlapping chunks,
and builds both indexes. The second displays the manifest and sample chunks,
including source, heading, ID and body-token offsets.

Chunking defaults to 160 body tokens with 32 tokens of overlap **within each
section**. Short sections remain one chunk; overlap is needed only when a section
spans multiple windows. The chunker reserves room for the title, heading and
special tokens and checks the complete encoder input against the model's token
limit. It preserves source text using tokenizer character offsets.

The embedding model is `sentence-transformers/all-MiniLM-L6-v2`, pinned to
revision `c9745ed1d9f207416be6d2e6f8de32d1f16199bf`. It produces 384-dimensional
vectors. Documents use `encode_document`; questions use `encode_query`.

The generated `storage/index/` contains:

| File | Purpose |
| --- | --- |
| `chunks.json` | Chunk text, source, heading, stable ID and token offsets |
| `lexical.json` | BM25 document lengths, parameters and term-frequency postings |
| `vectors.npy` | Normalized float32 embedding matrix; loaded without pickle |
| `manifest.json` | Model revision, corpus fingerprint, dimensions, counts and checksums |

Editing, adding, renaming or removing a document makes the index stale. Re-run
`index` after changing the corpus. Checksums also detect interrupted or damaged
index files. Rebuild with one writer at a time; this is a local demo index.

### 2. Retrieve and inspect all three rankings

```bash
python -m hybrid_rag search "Under LIB-204, how many books may an undergraduate borrow?"
python -m hybrid_rag search "My computer broke and I need a device to study for a few days."
python -m hybrid_rag search "Can I withdraw in week six, and would any tuition be refunded?" --json
```

Each search shows BM25, dense and fused rankings side by side. Add
`--mode bm25`, `--mode dense` or `--mode hybrid` to show only one of them; the
`--json` and `--output` results then contain only that ranking. Each result
includes its source, heading, BM25 score, cosine similarity and candidate rank
in both branches. For `ask`, `--mode` instead selects which ranking's excerpts
are sent to the answer step, and all three rankings are still shown afterwards.

### 3. Set your API key and generate answers

Create a key in your [OpenAI API dashboard](https://platform.openai.com/api-keys)
and add it to `.env` in this repository's root. The CLI and Streamlit demo load
this file automatically. A blank `.env` is provided in this local folder.


```bash
cp .env.example .env
```

On PowerShell use `Copy-Item .env.example .env`. Edit `.env`:

```dotenv
OPENAI_API_KEY=your-api-key
OPENAI_MODEL=gpt-6-luna
```

On macOS or Linux:

```bash
export OPENAI_API_KEY="your-api-key"
```

On Windows PowerShell:

```powershell
$env:OPENAI_API_KEY = "your-api-key"
```

Then execute:

```bash
python -m hybrid_rag ask "Can I withdraw in week six, and would any tuition be refunded?" --top-k 2 --show-prompt
```

The answer step labels retrieved excerpts `[S1]`, `[S2]`, and so on, includes them
in the prompt, and instructs the LLM to answer only from those excerpts. The
program displays the generated answer and the source-to-label mapping. Use
`--show-prompt` to inspect the exact messages or `--json` for the full trace.
Citations may be single (`[S1]`), grouped (`[S1, S2]`, `[S1; S2]`) or ranges
(`[S1-S3]`). If the LLM finds no answer in the excerpts it replies with the fixed
insufficient-evidence sentence; that is reported as an abstention
(`abstained_by: "model"`), not as a citation failure. An abstention by the
similarity gate is reported as `abstained_by: "relevance_gate"`.
The key is read from the environment or project `.env`
and is excluded from prompts and saved
answer traces. Keep the key out of your source files and GitHub repository.
API calls are billed according to your OpenAI project's usage. Missing keys,
authentication errors, quota limits and incomplete responses produce explicit
errors. There is no silent fallback to a different answer mode.

To select a model explicitly:

```bash
python -m hybrid_rag ask "What are the CS-301 prerequisites?" --model gpt-6-luna
```

### 4. Run the interactive demonstration

```bash
streamlit run app.py
```

Open the local URL printed by Streamlit. Click **Build / rebuild index** if
needed and enter a question. **OpenAI** is the default answer mode and reads
`OPENAI_API_KEY` from the environment or project `.env`. The four tabs
show the answer and evidence, side-by-side retrieval rankings, document processing
details, and the exact LLM prompt. Select **extractive** to explore the interface
without making an API call. API keys are not written into answer exports or index files.

## Retrieval formulas and configuration

BM25 uses `k1 = 1.2`, `b = 0.75` and positive IDF:

```text
idf(t) = ln(1 + (N - df(t) + 0.5) / (df(t) + 0.5))
BM25(q,d) = sum over distinct query terms t of
  idf(t) * tf(t,d) * (k1 + 1)
  / (tf(t,d) + k1 * (1 - b + b * len(d) / avg_len))
```

Both documents and questions are lowercased, tokenized and filtered using the
same small stop-word list. A policy code is one term, counted once: `CS-301`,
`CS301` and `cs301` all become `cs-301`. In a question, a spaced form such as
`CS 301` or `cs 301` is joined to `cs-301` only when the index contains that
code, so text such as `WEEK 8`, `GPA 3` or `week 12` stays two terms. Write codes
in documents with a hyphen (`CS-301`). Decimals such as `2.5` stay one term, and
`1,200` becomes `1200`. There is no stemming. Terms not present in a document
contribute zero. Index schema version 4 uses this tokenizer. Versions 1 to 3 are
rejected; rebuild an older index with `python -m hybrid_rag index`.

Normalized dense embeddings are compared by a NumPy dot product, equivalent to
cosine similarity. This exact vector scan is suitable for the small collection;
a vector database or approximate nearest-neighbor index is unnecessary here.

Each branch returns up to `candidate_k = 10` positive-score candidates. RRF uses
their **ranks**, because raw BM25 and cosine scores have different scales:

```text
fusion(d) = (1 - w) / (60 + keyword_rank(d))
            + w / (60 + semantic_rank(d))
```

Ranks start at one. A document absent from a branch contributes zero in that
branch. The default semantic weight `w` is 0.5; `top_k` defaults to four excerpts.
Scores are not probabilities. The implementation breaks equal scores by the
stable chunk order.

```bash
python -m hybrid_rag index --chunk-size 160 --overlap 32
python -m hybrid_rag search "CS-301 project requirements" --top-k 3 --candidate-k 10 --dense-weight 0.6
python -m hybrid_rag ask "How long is a laptop loan?" --mode dense --generator extractive
python -m hybrid_rag index --data-dir ./my_documents --index-dir ./storage/custom
python -m hybrid_rag ask "Your question" --data-dir ./my_documents --index-dir ./storage/custom
```

`--data-dir` and `--index-dir` must follow the subcommand. Custom documents must be
UTF-8 Markdown or text; convert PDFs to text first. Use descriptive Markdown
headings. Rebuild when chunk settings change. Questions longer than the embedding
model limit are rejected to avoid silently truncating their meaning.

