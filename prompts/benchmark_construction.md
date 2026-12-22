# Prompts for benchmark construction

The 286 benchmark questions and their gold answers were written with an AI assistant (Claude, Anthropic) from
excerpts of the course slides. The prompts below show the form of the prompts for each question type, as in Appendix C of the paper.

The output of this step is stored in `benchmark/parts/*.jsonl` (one file per lecture, plus `MH` for multi-hop,
`NM` for near-miss and `OOS` for out-of-scope questions). `benchmark/build_benchmark.py` merges these files into
`benchmark/course_questions.jsonl` after checking that every gold slide exists and has extractable text, and
`benchmark/v2_rewrite.py` removes explicit references to the course ("according to Lecture 2") from the question
texts.

## Answerable question (one slide excerpt per call, one batch per lecture)

```
You are given text from a lecture slide in a data science course. Write one question that a student could answer
using only this text, and a short reference answer based only on its content. Do not use outside knowledge. Return
the question, the answer, the key points the answer must contain, and the slide number.
```

## Multi-hop question

```
You are given text from slides of several lectures in a data science course. Write one question that needs
information from more than one of these slides, and a short reference answer based only on their content.
Return the question, the answer, the key points and the slide numbers used.
```

## Near-miss question

```
You are given text from a lecture slide in a data science course. Write one question on a closely related topic
that this text does not answer. Return only the question.
```

## Out-of-scope question

```
Write one question that a data science student might ask but that is not covered by the course slides. Return
only the question.
```

## Checks after generation

Gold slide numbers were verified manually. The course instructor checked a random sample of 50 answerable
questions (`benchmark/review_sample_50.json` lists their ids); the authors checked all other items.
