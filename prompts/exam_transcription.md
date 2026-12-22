# Prompt for exam transcription

The 150 instructor-marked answers were handwritten. Photographs of the marked scripts were transcribed with an AI
assistant (Claude, Anthropic). The instruction below shows the form of the prompt, as in Appendix C of the paper. The photographs are not part of this repository.

```
Transcribe the student's handwritten answer from the photograph of the exam script. Copy the text exactly as
written, without correcting or interpreting it. Keep the answer parts (a), (b), ... separate. Write
[unreadable] for any word you cannot read. If a part has no answer, leave it empty. Also read the points the
instructor wrote next to each part and the total, and return them with the transcription.
```

## Checks after transcription

- The instructor's marks were checked manually against the photographs.
- Transcriptions were spot-checked at random against the photographs.
- Papers with a missing page or part, and duplicate photographs, were removed.
- No student names were kept. Each answer is identified only by its exam set, question and a paper number.

The result is `benchmark/instructor_exam/answers.jsonl` (150 answers, 628 parts) with the questions and reference
answers in `benchmark/instructor_exam/questions.json`.
