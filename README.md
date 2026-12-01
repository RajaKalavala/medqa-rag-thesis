# Systematic Comparison of Retrieval-Augmented Generative AI Architectures for Evidence-Based Medical Question Answering with Explainability and Hallucination Control

> **MSc Thesis** — MSc in Artificial Intelligence and Machine Learning
> **Author:** Raja Kalavala
> **Institution:** Liverpool John Moores University (LJMU)

---

## Summary

Large Language Models (LLMs) achieve strong scores on medical board-exam
questions, but in a clinical setting raw accuracy is not enough: an answer must
be **grounded in verifiable evidence**, **explainable**, and **honest about its
own uncertainty**. This thesis investigates whether — and how — Retrieval-
Augmented Generation (RAG) closes that gap.

The work performs a **systematic, controlled comparison of RAG architectures**
for evidence-based medical question answering on the
[MedQA](https://github.com/jind11/MedQA) benchmark. Holding the generator,
prompts, and evaluation harness fixed, it progressively varies only the
_retrieval_ component — from a no-retrieval baseline through sparse, dense,
hybrid, multi-hop, and complexity-adaptive RAG — and measures the effect on
answer accuracy, retrieval quality, faithfulness, and hallucination.

On top of the comparison, the project adds three capabilities that matter for
real-world trust:

- **Hallucination control** — confidence signals and a selective-answering
  (rejection) mechanism that lets the system abstain rather than guess.
- **Explainability (XAI)** — LIME and SHAP attributions over retrieved passages,
  plus cross-architecture agreement analysis, to show _why_ an answer was given.
- **Error taxonomy** — a structured labelling and analysis of failure modes to
  characterise _where and why_ each architecture breaks down.

The pipeline culminates in a synthesis stage that aggregates, normalises, and
ranks the architectures to recommend the best evidence-grounded configuration.

## Research Objectives

1. **Compare** RAG retrieval architectures under identical conditions to isolate
   the contribution of retrieval to medical QA performance.
2. **Quantify hallucination** and evaluate faithfulness of generated answers to
   the retrieved evidence using the RAGAS framework.
3. **Control hallucination** through confidence-based selective answering, and
   measure the accuracy/coverage trade-off of abstention.
4. **Explain** model decisions via passage-level XAI (LIME/SHAP) and assess the
   stability of explanations across architectures.
5. **Characterise failures** with an error taxonomy and synthesise an overall
   ranking and recommendation.

## Architectures Compared

| #   | Architecture      | Retrieval approach                          |
| --- | ----------------- | ------------------------------------------- |
| 1   | **Base LLM**      | No retrieval (closed-book baseline)         |
| 2   | **Naive RAG**     | Dense vector retrieval                      |
| 3   | **Sparse RAG**    | BM25 keyword retrieval                      |
| 4   | **Hybrid RAG**    | Dense + sparse fusion                       |
| 5   | **Multi-Hop RAG** | Iterative, multi-step retrieval             |
| 6   | **Adaptive RAG**  | Complexity-aware routing between strategies |

## Evaluation

Answers are scored on two complementary axes, with a fixed generator
(`llama-3.3-70b-versatile`) and an LLM judge (`claude-sonnet-4-6`) for RAGAS:

- **Answer quality** — Accuracy / Exact Match, Answer Correctness.
- **Retrieval quality** — Recall@{3,5,10}, MRR.
- **Faithfulness & grounding (RAGAS)** — Faithfulness, Hallucination Rate,
  Answer Relevance, Context Precision, Context Recall.
- **Efficiency** — latency and cache statistics per run.

Each experiment is run across several dataset splits — a `smoke_50` sanity
check, a curated `golden_234` set, a `test_1273` split, and the `full_12723`
corpus — following the `<experiment>__<split>_<count>` convention.

## Tech Stack

- **Language / env:** Python 3.12 (macOS, Apple Silicon, CPU-only)
- **Generation:** Groq (`llama-3.3-70b-versatile`), OpenAI, Anthropic Claude
- **Retrieval & embeddings:** `sentence-transformers`, `faiss-cpu`,
  `rank-bm25`, `chromadb`, LangChain
- **Evaluation & XAI:** `ragas`, `lime`, `shap`, `scikit-learn`
- **Data & notebooks:** `pandas`, `numpy`, `pyarrow`, Jupyter
- **Demo UI:** `streamlit`, `plotly`

## Project Structure

```
medqa-thesis-project/
├── medqa-data/                 # Raw source data (read-only inputs)
│   ├── questions/              #   MedQA questions by origin (US, Mainland, Taiwan)
│   └── textbooks/              #   Medical textbook corpus (en, zh_paragraph, zh_sentence)
│
├── data/                       # Processed / derived artifacts (generated from medqa-data)
│   ├── processed/              #   Chunks, embeddings, complexity & golden eval sets, EDA summary
│   ├── indices/                #   Search indices: bm25.pkl (sparse) + chroma_textbooks (dense)
│   └── cache/                  #   Sharded LLM/eval response cache (groq, openai, ragas)
│
├── src/                        # Reusable library (the implementation)
│   ├── data/                   #   Loading, chunking, embedding, index building
│   ├── retrieval/              #   RAG strategies: none, naive, sparse, hybrid, multi_hop, adaptive
│   ├── generation/             #   LLM answer generation (groq/openai clients + prompts)
│   ├── eval/                   #   Scoring: non-LLM metrics, RAGAS evaluation, runner
│   ├── confidence/             #   Confidence signals & answer rejection logic
│   ├── xai/                    #   Explainability: LIME, SHAP, cross-architecture agreement
│   ├── taxonomy/               #   Question categorisation, labelling & error analysis
│   ├── synthesis/              #   Results aggregation, normalisation, ranking, recommendation
│   └── utils/                  #   Shared helpers (caching)
│
├── notebooks/                  # Sequential experiments (00–04 build pipeline, exp01–exp16 run studies)
│
├── results/                    # Experiment outputs (one dir per experiment × dataset split)
│                               #   each with predictions.jsonl, retrieval.jsonl,
│                               #   ragas_scores.csv, summary.json
│
├── tests/                      # Unit tests (one test_*.py per src module)
│
├── requirements.txt            # Python dependencies
└── README.md
```

## Workflow

The naming convention `<experiment>__<split>_<count>` ties the pipeline together:
a notebook runs an experiment using code in `src/`, reads from `data/`, and
writes outputs to `results/`.

1. **Build** (`notebooks/00`–`04`) — EDA, corpus chunking, embeddings/indices,
   smoke test, and golden evaluation dataset.
2. **Experiment** (`notebooks/exp01`–`exp16`) — base LLM → naive / sparse /
   hybrid / multi-hop RAG → adaptive routing → confidence & rejection → XAI
   (LIME/SHAP) → error taxonomy → final synthesis and ranking. Each
   `*_ragas.ipynb` runs RAGAS evaluation for its experiment.

## Application (`app/`)

The [`app/`](app/) folder holds the packaged Python version of the study (`medqa-rag`): the four RAG pipelines, evaluation runner, config, tests and deployment files, moved here from the former `medqa-thesis-app` repo so the whole thesis lives in one place. See [`app/README.md`](app/README.md) to run it.

## Setup

```bash
# 1. Install dependencies (Python 3.12 recommended)
pip install -r requirements.txt

# 2. Configure API keys in a .env file at the project root
#    GROQ_API_KEY=...
#    OPENAI_API_KEY=...
#    ANTHROPIC_API_KEY=...

# 3. Launch the notebooks
jupyter notebook
```

Run the notebooks in order: build the pipeline (`00`–`04`) first, then the
experiments (`exp01`–`exp16`).

---

_This repository accompanies the MSc thesis submitted by Raja Kalavala to Liverpool John
Moores University in partial fulfilment of the degree of MSc in
Artificial Intelligence and Machine Learning._
