# Study Companion: code and data

Code and data for the paper "Study Companion: Local RAG Tutoring and LLM-Based Short-Answer Grading for
Data Science Education" (anonymous submission).

Study Companion has two parts:
1. a **tutor**: a local retrieval-augmented generation (RAG) assistant that answers course questions from the
   lecture slides, with citations and a refusal gate;
2. a **grader**: an LLM judge that scores short student answers against a reference answer, followed by a
   numeric check for calculation parts.

Everything runs locally. Generation and judging use [Ollama](https://ollama.com) models; embeddings use
sentence-transformers; the vector store is Qdrant.

## Contents

| Folder | What is in it |
|---|---|
| `app/`, `agents/`, `knowledge_base/` | The Streamlit app, the tutor (`agents/tutor.py`), and the indexing and hybrid retrieval code (BM25 + dense, reciprocal rank fusion). |
| `benchmark/course_questions.jsonl` | The course benchmark: 286 questions with gold answers, gold slides and question types. `benchmark/parts/` holds the per-lecture source files it is built from. |
| `benchmark/run_eval.py` | Retrieval and answer evaluation on the benchmark (`reindex.py` builds the frozen evaluation collections). |
| `benchmark/rag_ablation.py` | Answers with and without retrieval (RQ3). |
| `benchmark/instructor_exam/` | The 150 instructor-marked exam answers (`answers.jsonl`, `questions.json`) and the grading scripts: `grade_exam.py`, `regrade_ds.py` (data science prompt), `number_check.py`, `pooled_all.py`, `bootstrap_ci.py`, `criterion_ablation.py`, `length_bias.py`, `leniency_tests.py`. |
| `benchmark/external/` | Mohler short-answer data, SBERT baseline, and BEIR SciFact. |
| `prompts/` | The prompts for benchmark construction and exam transcription (the judge and tutor prompts are in the code). |
| `benchmark/results/` | Outputs of the runs reported in the paper (no figures are included). |

The exam data contain only the exam set, question, paper number, typed answer parts and the instructor's
mark. No student names and no exam photographs are included.

## Not included

- The course slides (they are not ours to share). The tutor and the retrieval evaluation need them indexed;
  see "Indexing" below.
- The Mohler dataset and SciFact data, which are downloaded by the scripts from their public sources.
- Qdrant credentials. Copy `.env.example` to `.env` and fill in your own.

## Setup

```bash
python -m venv .venv
.venv/bin/python -m pip install -r requirements.txt      # Windows: .venv\Scripts\python.exe
python -m spacy download en_core_web_sm
ollama pull llama3.2:1b && ollama pull llama3.2:3b && ollama pull llama3:8b && ollama pull qwen2.5:7b
```

Set `QDRANT_URL` and `QDRANT_API_KEY` (see `.env.example`). All commands below are run from the project root.

## Reproducing the main results

**1. Grading the 150 instructor-marked answers (Section 5).** This needs no slides and no Qdrant.

```bash
python benchmark/instructor_exam/regrade_ds.py                        # 3B, then 8B (data science prompt, number check)
python benchmark/instructor_exam/regrade_ds.py --models qwen2.5:7b    # Qwen 2.5 7B
python benchmark/instructor_exam/grade_exam.py --grader rubric --llm llama3.2:1b   # 1B rubric baseline
python benchmark/instructor_exam/paper_results.py                    # prints the Section 5 and Appendix tables
```

`paper_results.py` needs no model: it reads the judge outputs in `benchmark/results/instructor_exam_ds/` (already
included) and prints the main table, the per-set tables, the paired bootstrap differences, the leniency numbers,
the criterion ablation and the exam data statistics. `pooled_all.py` writes the same pooled numbers to
`pooled_all.json`. Each run resumes where it stopped. Seeds, temperature (0.3) and two runs per answer are fixed in
`benchmark/external/mohler_judge.py`. The judge prompt is built in that file; the three data science examples
are in `regrade_ds.py` (`python benchmark/instructor_exam/regrade_ds.py --check` prints the full prompt).
Model outputs: `benchmark/results/instructor_exam_ds/`. The number check is in `number_check.py` and is applied
by `regrade_ds.py`.

**2. Mohler baseline** (Section 5, "Comparison on Mohler"; uses the Mohler examples in the prompt).

```bash
python benchmark/external/mohler_sbert.py
python benchmark/external/mohler_grader.py --sample 300 --llm llama3.2:1b
python benchmark/external/mohler_judge.py --llm llama3.2:3b
python benchmark/external/mohler_judge.py --llm llama3:8b
python benchmark/external/mohler_judge.py --llm llama3:8b --length-note
python benchmark/instructor_exam/bootstrap_ci.py       # confidence intervals
python benchmark/instructor_exam/length_bias.py        # length bias
python benchmark/instructor_exam/leniency_tests.py
```

**3. Retrieval on the course benchmark (Section 4).** Needs the course slides indexed.

```bash
python benchmark/reindex.py --embedding minilm        # and: --embedding bge-small
python benchmark/run_eval.py                          # retrieval only
python benchmark/run_eval.py --with-llm               # plus tutor answers
python benchmark/run_eval.py --embedding bge-small
python benchmark/multihop_experiment.py --embedding bge-small [--decompose]
python benchmark/external/beir_scifact.py             # SciFact check
```

**4. With and without retrieval (RQ3).**

```bash
python benchmark/rag_ablation.py --llm llama3.2:1b
python benchmark/rag_ablation.py --llm llama3.2:3b
```

Outputs: `benchmark/results/ablation/`.

## Indexing

To use the tutor or re-run the retrieval evaluation on your own course, upload PDF or PPTX files in the app
(`streamlit run app/streamlit_app.py`) or call `knowledge_base/pipeline.py`. The benchmark questions refer to
the slides of our course, so retrieval numbers can only be reproduced with the same slides.
