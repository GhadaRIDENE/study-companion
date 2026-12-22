"""
Text Mining exam, Part/Problem 1 - Topic modeling (LDA / NMF), 10 points, versions A, B, C, E.
Transcribed from the photos sent on 2026-12-04 (zip 'Text mining midterm 1', IMG_8462 - IMG_8485; IMG_8472 not in
the set, IMG_8467(1) duplicate). 22 papers; IMG_8464 is the continuation of IMG_8463 (its part f).

Official points per part are printed on the sheet: a 1, b 2, c 2, d 2, e 1, f 2.
Professor's marks: a tick (= full points) or a deduction ('-1', '-2', '-5' over several blank parts, '0.5') next to
the parts. Only IMG_8462 (10) and IMG_8463 (8) have the Part 1 score written; the other pages show only the whole
exam total (/30), so their Part 1 score = 10 minus the deductions written next to the parts (unmarked = full).
Each paper is graded part by part and the grader's total is compared with this score.
Student names are not stored.
"""

POINTS = {"a": 1, "b": 2, "c": 2, "d": 2, "e": 1, "f": 2}

_INTRO = ("Topic modeling. An LDA model with K = 3 topics was fitted to a toy corpus with a vocabulary of six words. "
          "Topic-word probabilities phi_k = P(word | topic k): {phi}. Topic mixtures theta_d of three documents "
          "(one entry is hidden): {theta}. ")


def _question(phi, theta, b, c, d, e, f):
    return (_INTRO.format(phi=phi, theta=theta)
            + "(a) Compute the hidden entry of theta and the dominant topic (number) of D1, D2 and D3. "
            + f"(b) Using the generative story of LDA, compute the probability that a word drawn from D1 is {b}. "
              "Show your working. "
            + f"(c) In the same way compute the probability that a word drawn from D2 is {c} "
            + f"(d) {d} (e) {e} (f) {f}")


_D_PLAIN = ("LDA and NMF are two popular topic models. Give two differences between them (think of: the values they "
            "typically take as input, the meaning of the document-topic values, reproducibility).")
_REF_D = ("Input: LDA works on raw word counts (bag of words), NMF takes any non-negative matrix, usually TF-IDF. "
          "Document-topic values: in LDA they are probabilities of a topic mixture (each row sums to 1); in NMF they "
          "are non-negative weights (W in V = W H) that are not probabilities. Reproducibility: LDA is stochastic, "
          "different random seeds give different topics; NMF with a deterministic initialisation (e.g. nndsvd) gives "
          "the same result every run. Any two of these.")
_REF_F = ("(i) LDA inference is stochastic: it starts from a random initialisation (random topic assignments / "
          "parameters) and the objective has many local optima, so different seeds converge to different topics. "
          "(ii) Stop-word removal was forgotten. Very frequent function words occur in every document, so they get "
          "high probability in every topic, carry no topical meaning and hide the informative words that "
          "distinguish the topics.")

QUESTIONS_TM = {
    "lda_A": {
        "exam": "topic", "lecture": "Text Mining (topic modeling)", "max_points": 10, "points": POINTS,
        "text": _question(
            "Topic 1: bank 0.26, dose 0.08, flu 0.12, goal 0.07, loan 0.39, match 0.08; Topic 2: bank 0.08, dose 0.07, "
            "flu 0.12, goal 0.38, loan 0.07, match 0.28; Topic 3: bank 0.14, dose 0.32, flu 0.24, goal 0.05, loan 0.14, "
            "match 0.11",
            "D1: 0.69, 0.09, 0.22; D2: 0.07, 0.59, 0.34; D3: 0.36, 0.16, ?",
            '"match"', '"dose". If D2 contains 200 words, how many occurrences of "dose" do you expect?', _D_PLAIN,
            "A news corpus contains articles from about 10 distinct sections. What do you expect to see in the topics "
            "for K = 2, and what for K = 100? Answer in 2-3 sentences.",
            'Two runs of LDA on the same data that differ only in the random seed give different topics. Why? Every '
            'topic is headed by the words "the, of, to, and". Which preprocessing step was forgotten, and why does it '
            'matter? (1-2 sentences each.)'),
        "reference": {
            "a": "Hidden entry: theta(D3, Topic 3) = 1 - 0.36 - 0.16 = 0.48. Dominant topics: D1 Topic 1 (0.69), "
                 "D2 Topic 2 (0.59), D3 Topic 3 (0.48).",
            "b": "P(match | D1) = sum_k theta(D1,k) phi_k(match) = 0.69 x 0.08 + 0.09 x 0.28 + 0.22 x 0.11 = "
                 "0.0552 + 0.0252 + 0.0242 = 0.1046.",
            "c": "P(dose | D2) = 0.07 x 0.08 + 0.59 x 0.07 + 0.34 x 0.32 = 0.0056 + 0.0413 + 0.1088 = 0.1557. "
                 "Expected occurrences in 200 words = 200 x 0.1557 = 31.1, about 31.",
            "d": _REF_D,
            "e": "K = 2 is far fewer than the 10 sections: several sections are merged into each topic, so the topics "
                 "are broad and mixed. K = 100 is far more: sections are split into many small, redundant or "
                 "near-duplicate topics that are hard to interpret.",
            "f": _REF_F,
        },
    },
    "lda_B": {
        "exam": "topic", "lecture": "Text Mining (topic modeling)", "max_points": 10, "points": POINTS,
        "text": _question(
            "Topic 1: chorus 0.09, garlic 0.33, guitar 0.13, orbit 0.07, oven 0.31, rocket 0.07; Topic 2: chorus 0.14, "
            "garlic 0.10, guitar 0.06, orbit 0.39, oven 0.07, rocket 0.24; Topic 3: chorus 0.38, garlic 0.03, "
            "guitar 0.31, orbit 0.04, oven 0.12, rocket 0.12",
            "D1: 0.21, 0.68, 0.11; D2: 0.14, 0.24, 0.62; D3: ?, 0.21, 0.37",
            '"guitar"', '"oven". If D2 contains 400 words, how many occurrences of "oven" do you expect?',
            "Give two differences between LDA and NMF (for instance: reproducibility across runs, the values typically "
            "used as input, the meaning of the document-topic values).",
            "A collection of product reviews covers about 8 distinct product categories. What do you expect to see in "
            "the topics for K = 2, and what for K = 80? Answer in 2-3 sentences.",
            'Fitting LDA with random_state=0 and with random_state=1 on the same data gives clearly different topics. '
            'Why? Every topic is headed by the words "the, and, of, in". Which preprocessing step was forgotten, and '
            'why does it matter? (1-2 sentences each.)'),
        "reference": {
            "a": "Hidden entry: theta(D3, Topic 1) = 1 - 0.21 - 0.37 = 0.42. Dominant topics: D1 Topic 2 (0.68), "
                 "D2 Topic 3 (0.62), D3 Topic 1 (0.42).",
            "b": "P(guitar | D1) = 0.21 x 0.13 + 0.68 x 0.06 + 0.11 x 0.31 = 0.0273 + 0.0408 + 0.0341 = 0.1022.",
            "c": "P(oven | D2) = 0.14 x 0.31 + 0.24 x 0.07 + 0.62 x 0.12 = 0.0434 + 0.0168 + 0.0744 = 0.1346. "
                 "Expected occurrences in 400 words = 400 x 0.1346 = 53.8, about 54.",
            "d": _REF_D,
            "e": "K = 2 is far fewer than the 8 categories: several categories are merged into each topic, giving two "
                 "broad, mixed topics. K = 80 is far more: categories are split into many small, redundant or "
                 "near-duplicate topics that are hard to interpret.",
            "f": _REF_F,
        },
    },
    "lda_C": {
        "exam": "topic", "lecture": "Text Mining (topic modeling)", "max_points": 10, "points": POINTS,
        "text": _question(
            "Topic 1: chip 0.09, cloud 0.14, rain 0.05, senate 0.28, storm 0.13, vote 0.31; Topic 2: chip 0.09, "
            "cloud 0.09, rain 0.37, senate 0.08, storm 0.26, vote 0.11; Topic 3: chip 0.34, cloud 0.28, rain 0.04, "
            "senate 0.12, storm 0.09, vote 0.13",
            "D1: 0.11, 0.21, 0.68; D2: 0.72, 0.12, 0.16; D3: 0.18, ?, 0.36",
            '"vote"', '"storm". If D2 contains 200 words, how many occurrences of "storm" do you expect?',
            'A student claims: "LDA and NMF are the same method." Give two differences that show why this is wrong '
            '(hint: input values, document-topic values, determinism).',
            "A set of 5,000 support tickets covers roughly 12 distinct problem types. Describe the topics you expect "
            "for K = 3 and for K = 150. Answer in 2-3 sentences.",
            'You fit LDA twice on the same documents with identical settings except the random seed, and the topics '
            'differ. Why? Every topic is headed by the words "to, the, a, is". Which preprocessing step was '
            'forgotten, and why does it matter? (1-2 sentences each.)'),
        "reference": {
            "a": "Hidden entry: theta(D3, Topic 2) = 1 - 0.18 - 0.36 = 0.46. Dominant topics: D1 Topic 3 (0.68), "
                 "D2 Topic 1 (0.72), D3 Topic 2 (0.46).",
            "b": "P(vote | D1) = 0.11 x 0.31 + 0.21 x 0.11 + 0.68 x 0.13 = 0.0341 + 0.0231 + 0.0884 = 0.1456.",
            "c": "P(storm | D2) = 0.72 x 0.13 + 0.12 x 0.26 + 0.16 x 0.09 = 0.0936 + 0.0312 + 0.0144 = 0.1392. "
                 "Expected occurrences in 200 words = 200 x 0.1392 = 27.8, about 28.",
            "d": _REF_D,
            "e": "K = 3 is far fewer than the 12 problem types: several types are merged into each topic, giving a few "
                 "broad, mixed topics. K = 150 is far more: the problem types are split into many small, redundant or "
                 "near-duplicate topics that are hard to interpret.",
            "f": _REF_F,
        },
    },
    "lda_E": {
        "exam": "topic", "lecture": "Text Mining (topic modeling)", "max_points": 10, "points": POINTS,
        "text": _question(
            "Topic 1: code 0.36, flower 0.05, garden 0.06, server 0.32, ticket 0.09, train 0.12; Topic 2: code 0.04, "
            "flower 0.38, garden 0.31, server 0.06, ticket 0.13, train 0.08; Topic 3: code 0.08, flower 0.05, "
            "garden 0.07, server 0.12, ticket 0.33, train 0.35",
            "D1: 0.55, 0.25, 0.20; D2: 0.15, 0.20, 0.65; D3: 0.28, ?, 0.32",
            '"garden"', '"ticket". If D2 contains 400 words, how many occurrences of "ticket" do you expect?',
            "Compare LDA with NMF: name two differences (consider: the input values they usually receive, what the "
            "document-topic numbers mean, whether repeated runs agree).",
            "A collection of customer reviews contains about 8 distinct subjects. What typically happens to the topics "
            "when K = 3, and when K = 50? Answer in 2-3 sentences.",
            'Two LDA runs with different random seeds produce noticeably different topics. Explain why this can happen. '
            'The top words of most topics include "and, to, is, in". Which preprocessing step was probably omitted, '
            'and why is it useful? (1-2 sentences each.)'),
        "reference": {
            "a": "Hidden entry: theta(D3, Topic 2) = 1 - 0.28 - 0.32 = 0.40. Dominant topics: D1 Topic 1 (0.55), "
                 "D2 Topic 3 (0.65), D3 Topic 2 (0.40).",
            "b": "P(garden | D1) = 0.55 x 0.06 + 0.25 x 0.31 + 0.20 x 0.07 = 0.0330 + 0.0775 + 0.0140 = 0.1245.",
            "c": "P(ticket | D2) = 0.15 x 0.09 + 0.20 x 0.13 + 0.65 x 0.33 = 0.0135 + 0.0260 + 0.2145 = 0.2540. "
                 "Expected occurrences in 400 words = 400 x 0.254 = 101.6, about 102.",
            "d": _REF_D,
            "e": "K = 3 is fewer than the 8 subjects: several subjects are merged into each topic, giving broad, mixed "
                 "topics. K = 50 is far more: subjects are split into many small, redundant or near-duplicate topics "
                 "that are hard to interpret.",
            "f": _REF_F,
        },
    },
}


def tm(img, version, total, a="", b="", c="", d="", e="", f="", lost=None, note=""):
    """lost = points deducted per part, as marked by the professor; unmarked parts are full."""
    part_scores = {p: POINTS[p] - (lost or {}).get(p, 0) for p in POINTS}
    assert sum(part_scores.values()) == total, (img, part_scores, total)
    return {"exam": "topic", "id": f"TM-{img}", "photo": img, "question": f"lda_{version}", "professor_score": total,
            "part_scores": part_scores, "parts": {"a": a, "b": b, "c": c, "d": d, "e": e, "f": f}, "note": note}


PAPERS_TM = [
    # ------------------------------ version A ------------------------------
    tm(8462, "A", 10,
       a="theta(D3,T3) = 1 - 0.36 - 0.16 = 0.48. Dominant topics: D1 T1, D2 T2, D3 T3.",
       b="P(match | D1) = theta(D1,T1) P(T1, match) + theta(D1,T2) P(T2, match) + theta(D1,T3) P(T3, match) = "
         "0.69 x 0.08 + 0.09 x 0.28 + 0.22 x 0.11 = 0.1046",
       c="P(dose | D2) = 0.07 x 0.08 + 0.59 x 0.07 + 0.34 x 0.32 = 0.1557. Occurrences(dose) = P(dose | D2) x N = "
         "0.1557 x 200 = 31.14, about 31",
       d="LDA is not reproducible, its output changes even though the parameters remain the same. On the other hand "
         "NMF gives the same results when its parameters remain the same. LDA produces topic-word probabilities and "
         "topic mixtures of documents, while NMF produces a document-topic and a topic-word matrix with non-negative "
         "values.",
       e="For K = 2 it will merge separate topics together; for K = 100 it will tear the same topic into multiple "
         "pieces.",
       f="(i) LDA is a probability based method which is not reproducible. (ii) Stop word removal was forgotten. It "
         "causes a problem, because the words 'the, of, to, and' are too general, we use them in every context, so "
         "they appear in every topic, but they do not help to separate the topics from each other and create "
         "distinct topics.",
       note="Part 1 score 10 written on the page."),
    tm(8465, "A", 10,
       a="? = 1 - (0.36 + 0.16) = 0.48. Dominant topic: D1 Topic 1, D2 Topic 2, D3 Topic 3",
       b="P(match | D1) = theta_D1(Topic 1) x P(match | Topic 1) + (Topic 2) + (Topic 3) = (0.69 x 0.08) + "
         "(0.09 x 0.28) + (0.22 x 0.11) = 0.1046",
       c="P(dose | D2) = (0.07 x 0.08) + (0.59 x 0.07) + (0.34 x 0.32) = 0.1557. Expected occurrences of dose in "
         "D2 = 0.1557 x 200 = 31.14",
       d="LDA: (1) input: counts; (2) variation with the change of seed; (3) generative. NMF: (1) input: TF-IDF "
         "scores; (2) reproducible with fixed seed; (3) deterministic.",
       e="With K = 2, the distinction between the topics cannot be made and the totally different topics will be "
         "grouped in one. With K = 100, the same topic words shall repeat in multiple groups.",
       f="(i) LDA is prone to variations with variation in seed/initialization, so it gives different topics. "
         "(ii) Stop word removal was forgotten. It matters because these words are everywhere and contain no "
         "meaning/context and can result into wrong results.",
       note="All parts ticked."),
    tm(8466, "A", 4,
       a="D1 - Topic 1, D2 - Topic 2, D3 - Topic 3; theta = 1 - 0.52 = 0.48",
       b="(0.08 x 0.69) + (0.28 x 0.09) + (0.11 x 0.22)",
       c="(0.08 x 0.07) + (0.07 x 0.59) + (0.32 x 0.34) = 0.1557",
       d="LDA takes probabilities as value and NMF",
       e="For K = 2 the topics are highly relevant while for K = 100 the topics are diverse.",
       lost={"b": 1, "d": 2, "e": 1, "f": 2}, note="Marks: a, b, c ticked; '-1' near b, '-2' d, '-1' e, '-2' f."),
    tm(8467, "A", 4.5,
       a="theta = 0.48 (written into the table; 'How???'). No dominant topics.",
       b="phi = 0.69 x 0.08 + 0.09 x 0.28 + 0.22 x 0.11 = 0.1046",
       c="phi = (0.07 x 0.08 + 0.59 x 0.07 + 0.34 x 0.32) x 200 = 0.1557 x 200 = 31",
       lost={"a": 0.5, "d": 2, "e": 1, "f": 2}, note="Marks: a '0.5', b and c ticked, '-5' over d-f (blank)."),
    tm(8468, "A", 1,
       a="theta_3 = 1 - (0.36 + 0.16) = 0.48",
       lost={"b": 2, "c": 2, "d": 2, "e": 1, "f": 2}, note="'-9' over b-f (blank)."),
    tm(8469, "A", 10,
       a="theta = 1 - sum of D3 topics = 1 - (0.36 + 0.16) = 0.48",
       b="P(word | d) = P('match' | D1) = sum_k P('match' | topic k) P(topic k | D1) = (0.08, 0.28, 0.11) . "
         "(0.69, 0.09, 0.22) = 0.1046",
       c="Perplexity = e^(-1/N sum ln P(content | topic)) = e^(-1/200 x ln(0.1557)) = 1.009. Plenty as perplexity is "
         "low. P('dose' | D2) = 0.1557",
       d="LDA is not reproducible as it uses a random seed while NMF maintains a certain percentage of accuracy "
         "depending on init type. LDA aims to get words from a document when the topic is hidden while NMF treats "
         "document-topic values as a matrix W H.",
       e="K = 2 might lose or summarize meaning in that the topic won't be separable for 2 words, but when K = 100 "
         "there will be assured redundancy as certain topics will merge into other.",
       f="(i) Because LDA lacks a mechanism to maintain accuracy across seeds in a probabilistic nature. Each seed "
         "will have different outputs, unlike init='nndsvd' for NMF which maintains the first five accuracies as "
         "about 98%. (ii) Stop word. It matters because words like 'the', 'of' do not really show what the documents "
         "contain (words) topicwise, leading to unnecessary training and even overfitting.",
       note="All parts ticked."),
    tm(8470, "A", 7,
       a="D3: 1 - Topic 1 - Topic 2 => 1 - 0.36 - 0.16 = 0.48",
       b="'Match' is under topic 1, it has probability of 0.08 = 8/100. D1 has 69% of topic 1, P(topic 1 | D1) = 0.69 "
         "for each word. 0.69 x 0.08 = 0.0552",
       c="0.08 x 0.07 + 0.07 x 0.59 + 0.32 x 0.34 = 0.1557; 200 x 0.1557 = 31.14, about 31 occurrences",
       d="LDA is probabilistic generative model, NMF is factorization; NMF is additive matrix factorization. LDA is "
         "based on raw word count, NMF is based on TF-IDF.",
       e="(crossed out) For K = 100 topics will be smaller because of the high number of K.",
       f="(ii)",
       lost={"e": 1, "f": 2}, note="Marks: a, b, c ticked, '-1' e, '-2' f."),
    # ------------------------------ version B ------------------------------
    tm(8471, "B", 7,
       a="1 - (0.21 + 0.37) = 0.42",
       b="P(guitar | topic 1) = 0.13 x 0.21 = 0.027; P(guitar | topic 2) = 0.06 x 0.68 = 0.0408; P(guitar | topic 3) "
         "= 0.31 x 0.11 = 0.0341; total = 0.1019",
       c="400 x [(0.31 x 0.14) + (0.07 x 0.24) + (0.12 x 0.21)] = 400 x 0.0854 = 34.16 occurrences",
       d="LDA and NMF are used to predict topics in documents. LDA: is probabilistic, uses the alpha (means) and beta "
         "(mixing). NMF: uses word count, TF-IDF, can be 0, is faster and more certain.",
       e="K = 2: many words and small number of topics so will be very dense. K = 80: the words are spread across "
         "the topics, duplicates.",
       f="LDA will give different results as it's not deterministic and will choose randomly and also doesn't have "
         "same steps, gives answer directly after the setup. It's needed to eliminate the stop words in the "
         "preprocessing before the training so they are common in a lot of documents and don't give real reflect on "
         "the topics.",
       lost={"b": 1, "c": 2}, note="Marks: a ticked, '-1' b, '-2' c, d-f ticked."),
    tm(8473, "B", 5,
       a="theta = 1 - (0.21 + 0.37) = 0.42; dominant topic D1: Topic 2, D2: Topic 3, D3: Topic 1",
       b="P(guitar | D1) = P(guitar | Topic 1) P(Topic 1 | D1) + P(guitar | Topic 2) P(Topic 2 | D1) + "
         "P(guitar | Topic 3) P(Topic 3 | D1) = 0.13 x 0.21 + 0.06 x 0.68 + 0.31 x 0.11 = 0.1022",
       c="P(oven | D2) = P(oven | T1) P(T1 | D2) + P(oven | T2) P(T2 | D2) + P(oven | T3) P(T3 | D2) = 0.31 x 0.14 + "
         "0.07 x 0.62 + 0.12 x 0.37 = 0.1312. If D2 contains 400 words, we expect 52 occurrences.",
       lost={"d": 2, "e": 1, "f": 2}, note="Marks: a, b, c ticked; '-5' over d-f (blank)."),
    tm(8474, "B", 7,
       a="theta hidden = 1 - 0.21 - 0.37 = 0.42. Dominant topic D1: topic 2, D2: topic 3, D3: topic 1.",
       b="P(guitar | D1) = sum P(guitar | Topic k) P(topic k | D1) / 3 = (0.06 x 0.68 + 0.13 x 0.21 + 0.31 x 0.11) / 3 "
         "= 0.034",
       c="P(oven | D2) = sum P(oven | topic k) P(topic k | D2) / 3 = (0.31 x 0.14 + 0.07 x 0.24 + 0.12 x 0.62) / 3 = "
         "0.045 -> 18 words",
       d="LDA: not reproducibility, depends on seed, probability calculation, can't be = 0. NMF: reproducibility "
         "across run, can be = 0.",
       e="K = 2 -> too small, so the meaning of words is not separate into topics. K = 80 -> too large -> the topic "
         "can be redundance and nearly duplicate.",
       f="(i) LDA's result depends on random_state because the process they calculate, see from the current word and "
         "guess the topic by probability. (ii) Forgot to remove these words. We need to use library to remove these "
         "redundance words first because these words take a lot of number in every document.",
       lost={"b": 1, "c": 1, "d": 1}, note="Marks: '-1' b, '-1' c, '-1' d, e and f ticked."),
    tm(8475, "B", 10,
       a="? + 0.21 + 0.37 = 1, ? = 1 - 0.21 - 0.37 = 1 - 0.58 = 0.42. D1 = 0.68 (T2), D2 = 0.62 (T3), D3 = 0.42 (T1)",
       b="P(guitar | D1) = 0.21 x 0.13 + 0.68 x 0.06 + 0.11 x 0.31 = 0.1022; P(guitar | D1) about 10%",
       c="P(oven | D2) = 0.31 x 0.14 + 0.07 x 0.24 + 0.12 x 0.62 = 673/5000 = 0.1346; P(oven | D2) about 13%. If "
         "words = 400, P(oven | 400) = 400 x 13/100 = 52",
       d="LDA is probability based and it defines the probability of word in topic (document). LDA can cancel items, "
         "but cannot produce 0 values. NMF is an additive model, it adds values, and is far more better model for "
         "producing a value, it is more accurate, and performs better for document-topic. V = W X.",
       e="For 8 distinct categories, K = 2 is too small; instead of focusing on topics, it focuses on words. On the "
         "other hand, when we have K = 80, the model can better predict the topic-document based on the product "
         "categories we have.",
       f="(i) For LDA, we avoid any random_state = 0, because it does not define topics clearly. For LDA, we use "
         "random_state = 1 or other values. LDA doesn't perform well when random_state = 0. (ii) 'the, and, of, in' "
         "are STOPWORDS.",
       note="All parts ticked."),
    tm(8476, "B", 8,
       a="1 - (0.24 + 0.34) = 0.42",
       b="P(guitar) in topic 1 = 0.13, topic 2 = 0.06, topic 3 = 0.31; in D1 topic mixture has prob = 0.21, topic 2 "
         "0.68, topic 3 = 0.11. Prob(guitar) in topic 1 = 0.13/0.21 = 0.61; topic 2 = 0.06/0.68 = 0.08; topic 3 = "
         "0.31/0.11 = 2.81; P(guitar in D1) = 0.61 + 0.08 + 2.81 = 3.5",
       c="Probability of getting oven in topic 1 = 0.31, topic 2 = 0.07, topic 3 = 0.12; in D2 topic mixture prob = "
         "0.14, topic 2 = 0.24, topic 3 = 0.62. Prob of getting oven in topic 1 = 0.31/0.14 = 2.21, topic 2 = "
         "0.07/0.24 = 0.29, topic 3 = 0.12/0.62 = 0.19. Prob oven is drawn from D2 = 2.21 + 0.29 + 0.19 = 2.69",
       d="LDA is used when we want probabilities while NMF is a factorization technique which does not use "
         "probabilities but provides additive topics. LDA is seed sensitive, it's not reproducible, different seeds "
         "provide different results; NMF uses fixed initialization which is reproducible.",
       e="In K = 2 topics will be blended; in K = 80 topics will be fragmented.",
       f="Preprocessing step (garbage in and garbage out) which is used to remove stopwords was not used, therefore "
         "giving bad topics; it matters because it helps the model to focus only on the words that carry meaning.",
       lost={"b": 1, "c": 1}, note="Marks: '-1' b, '-1' c, e ticked; a, d, f unmarked."),
    tm(8477, "B", 10,
       a="theta = 0.42, D1 = Topic 2, D2 = Topic 3, D3 = Topic 1",
       b="0.21 x 0.13 + 0.68 x 0.06 + 0.11 x 0.31 = 0.1022",
       c="(i) 0.31 x 0.14 + 0.24 x 0.07 + 0.62 x 0.12 = 0.1346; (ii) 400 x 0.1346 = 53.84",
       d="LDA always gives non-zero values for topics, whereas NMF can give 0 to topics. NMF runs can be reproduced, "
         "whereas LDA is probabilistic model only.",
       e="In case of K = 2, probably only positive/negative reviews being assigned. In case of K = 80, very granular "
         "topics, some might have only few reviews being specific.",
       f="(i) Because LDA is a probabilistic model and different seeds will produce different outputs. (ii) "
         "Preprocessing step, because if we input garbage, we get output garbage. So we had to clean the text before.",
       note="All parts ticked."),
    tm(8478, "B", 7,
       a="theta = 1 - 0.21 - 0.37 = 1 - 0.58 = 0.42; D1 - Topic 2, D2 - Topic 3, D3 - Topic 1",
       b="D1 -> topic 2 (0.68) -> guitar (0.06): 0.68 x 0.06 = 0.04",
       c="D2 -> topic 3 (0.62) -> oven (0.12): 0.62 x 0.12 = 0.074; 400 x 0.62 x 0.12 = 400 x 0.074 = 29.6 -> 29 words",
       d="LDA uses word counts, while NMF uses TF-IDF; LDA is stochastic, it's reproducible with fixed seed while NMF "
         "is reproducible with init='nndsvd'; LDA creates a mixture of topics for documents, probabilities, while NMF "
         "creates two matrices W - document x topic and H - topic x word.",
       e="With K = 2 topics will blend together and similar ones will be represented together. With K = 80 topics "
         "will be very fractured, similar words or the same words will appear in a lot of topics.",
       f="LDA is a probability model and is stochastic so it is not reproducible with different random_state. Stop "
         "words were not removed which caused noise in the document and created one separate topic for them.",
       lost={"b": 1, "c": 2}, note="Marks: a ticked, '-1' b, '-2' c, d and f ticked."),
    tm(8479, "B", 10,
       a="theta = 0.42; 0.77, 1.13, 1.1",
       b="P = (0.13 x 0.21) + (0.06 x 0.68) + (0.31 x 0.11) = 0.0273 + 0.0408 + 0.0341 = 0.1022",
       c="p = 0.1346; p x 400 = 53.84",
       d="When LDA is started, suppose the number of topics and choose the word and assign to the topic and repeat. "
         "But NMF is to divide as docs x topic, topic x words, and adjust and assume to the correct score.",
       e="If K is too small, then word is possible to be assigned to both topics. And if K is too big then even it is "
         "not a topic but generates a specific topic.",
       f="(i) When we start LDA, first of all we give random score for each topic, so if state number is changed, it's "
         "possible to be going another result. It seems like gradient curve. (ii) remove ___. This kind of thing like "
         "'the, and, of' is not a topic, but it also will spend cost.",
       note="All parts ticked."),
    tm(8480, "B", 10,
       a="theta + 0.21 + 0.37 = 1 -> theta = 1 - 0.21 - 0.37 = 0.42. The dominant topics are the ones with largest "
         "probability: D1: Topic 2, D2: Topic 3, D3: Topic 1",
       b="LDA evaluates what topic the word belongs to & then calculates the topic mixture & word list. D1 has 0.21, "
         "0.68 & 0.11 probabilities for topics 1, 2, 3 respectively; for guitar to be in topic 1: 0.21 x 0.13 = "
         "0.0273, topic 2: 0.68 x 0.06 = 0.0408, topic 3: 0.11 x 0.31 = 0.0341; we add them all => 0.1022 => 10.22%",
       c="topic 1 & oven: 0.14 x 0.31 = 0.0434; topic 2 & oven: 0.24 x 0.07 = 0.0168; topic 3 & oven: 0.62 x 0.12 = "
         "0.0744 => 0.1346 => 13.46%. If we have 400 words: 400 x 13.46/100 = 53.84 occurrences",
       d="LDA inputs raw counts only, while NMF can input TF-IDF or counts. LDA is non-deterministic so it does not "
         "reproduce the same answers every time because of the random seed, while NMF can yield the same answer if "
         "the input is the same.",
       e="If K is 2 then it is too small, context is going to get mixed and will have non-correlated words in the "
         "topic. If K is 80 then it will create redundancy & words will duplicate across topics.",
       f="(i) A random seed yields a different starting assumption that LDA normally uses to get to the final answer. "
         "So if it starts with a different assumption & the method is probabilistic, we can never expect the same "
         "answer. (ii) We missed cleaning the document when vectorizing. Stop words are still present and this is "
         "what is called Garbage In Garbage Out: the stop words are going to dominate the topics, making the topics "
         "lose their meaning and focusing on these stop words instead of other words, because stop words are more "
         "found in a doc.",
       note="All parts ticked."),
    # ------------------------------ version C ------------------------------
    tm(8481, "C", 6,
       a="theta = 1 - (0.36 + 0.18) = 0.46; dominant: D1 = Topic 3, D2 = Topic 1, D3 = Topic 2",
       d="LDA is a probabilistic estimate that infers possible words from a document based on observed words. NMF "
         "relies on reducing the dimension of the document-term matrix.",
       e="A lower K, i.e. 3, will mix up the different topic themes, related topics could appear together. At K = 150 "
         "most topics/themes may be fragmented and difficult to interpret.",
       f="(i) LDA is a probabilistic estimate that relies on random seed for reproducibility. (ii) The removal of stop "
         "words did not happen hence they dominate the results.",
       lost={"b": 2, "c": 2}, note="Marks: a ticked, '-2' b, '-2' c (blank); d-f unmarked."),
    tm(8482, "C", 10,
       a="D3 -> P(T1 u T2 u T3) = 1, P(T2) = 1 - (0.18 + 0.36) = 0.46",
       b="P(D1) P(storm | topic) = 0.11 x 0.31 = 0.0341; 0.21 x 0.11 = 0.0231; 0.68 x 0.13 = 0.0884; sum = 0.1456",
       c="P(D2) P(storm | topic) = 0.72 x 0.13 = 0.0936; 0.12 x 0.26 = 0.0312; 0.16 x 0.09 = 0.0149; 0.1392 x 200 = "
         "27.84, about 28 occurrences",
       d="In LDA the order of input does not change the output while in NMF order determines the output. In LDA the "
         "higher value determines the topic while in NMF lower values have a greater impact.",
       e="For K = 3 the number of topics is fewer with the existence of a dominant word. For K = 150 the number of "
         "topics is fewer with the word distribution being almost even.",
       f="(i) The random seed determines the starting point of the LDA, hence when changed the model starts training "
         "with different weights giving different topics. (ii) Normalization; dropping of English conjunctions that "
         "do not give extra meaning to the document.",
       note="All parts ticked."),
    tm(8483, "C", 4,
       a="D3 = 0.18 + x + 0.36 => 1 = 0.18 + 0.36 + x, x = 0.46; D3 T2 = 0.46",
       b="P(vote | D1) = (0.11 x 0.31) + (0.21 x 0.11) + (0.13 x 0.68) = 0.0341 + 0.0231 + 0.0884 = 0.1456",
       c="P(storm | D2) = (0.13 x 0.72) + (0.26 x 0.12) + (0.09 x 0.16) = 0.0936 + 0.0312 + 0.0144 = 0.1392",
       d="LDA is a probability based model based on word distribution.",
       e="With K = 3 and 12 problems then making ... decision difficult to practice.",
       lost={"c": 1, "d": 2, "e": 1, "f": 2}, note="Marks: '-1' c, '-2' d, '-1' e, '-2' f (blank)."),
    tm(8484, "C", 10,
       a="1 - 0.18 - 0.36 = 1 - 0.54 = 0.46. Dominant topics: D1 = Topic 3, D2 = Topic 1, D3 = Topic 2",
       b="0.11 x 0.31 + 0.21 x 0.11 + 0.68 x 0.13 = 0.0341 + 0.0231 + 0.0884 = 0.1456 = 14.56%",
       c="0.72 x 0.13 + 0.12 x 0.26 + 0.16 x 0.09 = 0.0936 + 0.0312 + 0.0144 = 0.1392 = 13.92%. For a 200-word "
         "document, it is expected that 'storm' will appear around 28 times",
       d="The first difference between both methods is that LDA uses word frequency (a count) and NMF uses TF-IDF "
         "values. Another difference is that they serve to calculate two different validation metrics, LDA serves "
         "for perplexity and NMF serves for UMass.",
       e="With 12 problem types, a K = 3 will give a very small number of topics that are very wide, and a K = 150 "
         "will return lots of very small, often overlapping topics.",
       f="(i) Because the model is non-deterministic. With the same input data but different seed the result may "
         "vary. (ii) They forgot the step of removing stopwords, crucial to remove noise while text processing.",
       note="All parts ticked."),
    tm(8485, "C", 1,
       d="LDA uses raw word count as input, while NMF uses TF-IDF or counts. LDA is probabilistic while NMF is not, "
         "so NMF has no perplexity.",
       lost={"a": 1, "b": 2, "c": 2, "d": 1, "e": 1, "f": 2}, note="'-5' over a-c, '-1' d, '-3' over e-f (blank)."),
    # ------------------------------ version E ------------------------------
    tm(8463, "E", 8,
       a="1 - 0.32 - 0.28 = 0.4; D1 -> topic 1, D2 -> topic 3, D3 -> topic 2",
       b="0.55 x 0.06 + 0.25 x 0.31 + 0.2 x 0.07 = 0.1245",
       c="0.15 x 0.09 + 0.2 x 0.13 + 0.65 x 0.33 = 0.254; 400 x 0.254 = 101.6 (number of times ticket appears in 400 "
         "words)",
       e="At K = 50, we cannot create groups that are different enough to keep topics understandable, they will be "
         "very diluted. K = 3 is a better solution, there may be some overlap, but overall better groups will be "
         "formed.",
       f="(ii) The stop words were not filtered out. We need this step, because stopwords appear often, but carry no "
         "meaning. The models should not focus on these words. (i) This can happen because if the chosen K varies a "
         "lot at the start, the end result will also vary greatly.",
       lost={"d": 2}, note="Part 1 score 8 written on the page; d X (blank); f is on the extra page IMG_8464."),
]
