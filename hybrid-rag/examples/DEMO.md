# Demonstration guide

Use this sequence to demonstrate the assignment. Run commands from the repository
root after following the setup instructions in the main README.

## 1. Show the collection and processing

Open `data/README.md` and a few files under `data/documents/`. Explain that this
is an original, fictional university handbook with ten documents. It contains
exact policy codes and related information spread across different documents.

```bash
python -m hybrid_rag index
python -m hybrid_rag inspect
```

Show the source names, heading-aware chunks, body-token offsets, model revision,
corpus fingerprint, BM25 postings and dense matrix.
<!-- generated:index:start -->
The actual included run produced **30 chunks and 384-dimensional vectors**.
Each section of the bundled collection fits in one window at the default chunk size.
<!-- generated:index:end -->
Longer custom sections are split into overlapping windows; the automated tests verify overlap and full
token coverage.

## 2. Contrast exact-term and semantic retrieval

```bash
python -m hybrid_rag search "Under LIB-204, how many books may an undergraduate borrow?"
python -m hybrid_rag search "My computer broke and I need a device to study for a few days."
```

For the first question, check the book borrowing policy. For the second, look for
the temporary laptop loan policy in the IT document. Explain that semantic
similarity handles paraphrases, but it can also retrieve a nearby topic ahead of
the intended one. Inspect several candidates, not only the first result.

Show how a chunk present in both candidate lists receives two RRF contributions.
BM25 and cosine similarity use different score scales, so the fusion combines
their ranks rather than directly adding the raw scores.

## 3. Demonstrate retrieval-to-generation

Add `OPENAI_API_KEY` to the project-root `.env` (or set it in the environment)
as described in the main README, then run:

```bash
python -m hybrid_rag ask "Can I withdraw in week six, and would any tuition be refunded?" --top-k 2 --show-prompt
```

The expected factual result is:

> Withdrawal in week six is allowed because the course withdrawal deadline is
> the end of week eight. No tuition refund is available after week four.

The registration document and fees document establish different parts of the
answer. Show the retrieved excerpts, the exact prompt, the generated response
and its citations. The wording may vary between machines and model versions.
For this question, the top two excerpts contain both necessary policies; limiting
the context avoids including unrelated payment and account information.

To save your own actual API trace, append
`--output examples/answer.api.actual.json`. It will include the generated answer,
model name, exact prompt, source mapping and three retrieval rankings. Citation-label
validation only checks the labels, so also inspect claims against the source text.
No live OpenAI answer is bundled: no API key was configured during development.
The OpenAI integration is covered by mocked HTTP tests.

## 4. Show insufficient evidence

```bash
python -m hybrid_rag ask "Who won the 2022 FIFA World Cup?"
```

The real included run declines because retrieved similarity is too low and does
not invoke the LLM for that question. Explain that the relevance gate is a simple
heuristic. It also lets through a question whose policy code appears in a
retrieved excerpt, because a short lookup such as "What does LIB-204 say?" has
low dense similarity even when the right policy is ranked first. The fact that these examples decline does not prove that all
unanswerable questions will be detected.

## 5. Show the comparison and tests

```bash
python -m hybrid_rag evaluate
python -m pytest -q
RUN_INTEGRATION=1 python -m pytest -q
```

<!-- generated:evaluation:start -->
The actual saved evaluation uses 16 answerable questions, 2 negative questions,
3 retrieved chunks, 10 candidates per branch, equal fusion weights, and
the pinned MiniLM embedding model.

| Retrieval method | Hit@3 | Document Recall@3 | Document MRR@3 |
| --- | ---: | ---: | ---: |
| BM25 | 0.9375 | 0.9375 | 0.9375 |
| Dense | 0.9375 | 0.9375 | 0.9062 |
| Hybrid | 1.0000 | 1.0000 | 0.9375 |

The relevance gate stopped 2 of 2 negative questions and none of the answerable questions.
Highest MRR@3 in this run: BM25 and hybrid. Highest Recall@3: hybrid.
<!-- generated:evaluation:end -->

These are results for a tiny, authored collection, not a claim that one
method is universally best. The evaluation measures retrieval, not the factual
accuracy of generated answers.

## Saved artifacts

- `index.actual.json`: metadata from the real indexing run.
- `evaluation.actual.json`: full metrics, per-question rankings and negative checks.
- `answer.extractive.actual.json`: evidence-only preview, explicitly labeled.
- `answer.negative.actual.json`: an abstained question, with no LLM messages sent.
- `verification.actual.json`: final test and runtime verification record.

These artifacts are snapshots of the bundled collection. Regenerate all of
them, and the figures between the `generated` markers in this guide, in one run
(requires the embedding model; no API key needed):

```bash
python scripts/regenerate_examples.py
```

For an interactive presentation, run `streamlit run app.py`. The tabs expose the
same stages. **OpenAI** is the default answer mode; configure your API key in
`.env` or the environment to demonstrate LLM generation.
