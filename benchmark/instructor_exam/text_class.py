"""
Text Mining exam, Part 2 - Text classification (20 points). Transcribed from the photos sent on 2026-12-05
(zip 'New samples', IMG_8486 - IMG_8495): one full page per student with the answer and the professor's red marks.
10 papers, all complete. Student names are not stored.

Points per part are printed on the paper: a 3, b 3, c 4, d 3, e 3, f 4 = 20.
The professor wrote deductions per part in red (-1, -2, ...) and no total, so the paper total is 20 minus the
deductions (as for the topic-modeling set). IMG_8495 is the exception: its red numbers have no minus sign and are
read as points awarded (b 2, c 2, d 2, f 3; ticks on a and e = full marks).

These papers were graded AFTER the number check (number_check.py) was fixed on 2026-12-05: they are its test set.
"""

POINTS = {"a": 3, "b": 3, "c": 4, "d": 3, "e": 3, "f": 4}

QUESTIONS_TC = {
    "textclass": {
        "exam": "textclass", "lecture": "Text Mining (text classification)", "max_points": 20, "points": POINTS,
        "text": (
            "Text classification. A logistic-regression classifier separates sports (class 1) from politics "
            "(class 0). For a new news article, the TF-IDF values x of four words, their learned weights w and the "
            "bias b are: coach x = 0.6, w = +0.6; match x = 0.4, w = +1.4; vote x = 0.3, w = -2.3; minister x = 0.5, "
            "w = -2.4; bias b = -0.6. "
            "(a) Compute the score z, the probability P(sports | article) and the predicted class (decision "
            "threshold 0.5). Show your working. "
            "A three-class classifier for news articles was evaluated on 1,000 test documents. Confusion matrix "
            "(rows = true class, columns = predicted Sports / Economy / Science, then row total): Sports 56, 14, 10 "
            "(total 80); Economy 14, 845, 11 (total 870); Science 5, 24, 21 (total 50). "
            "(b) Compute the accuracy of the classifier and the accuracy of a baseline that always predicts the most "
            "frequent class. "
            "(c) Compute precision, recall and F1 of the class Science. Show your working. "
            "(d) The F1 scores of the other two classes are 0.96 (Economy) and 0.72 (Sports). Compute the macro-F1 "
            "and explain in one sentence why it is much lower than the accuracy. "
            "(e) A corpus of 1,500 labelled tickets is split into a stratified training set (80%) and test set "
            "(20%). A logistic regression is tuned on the training set with GridSearchCV (10-fold cross-validation) "
            "over C in {1, 10} and ngram_range in {(1,1), (1,2), (1,3)}, all combinations. How many documents are "
            "i. in the test set and ii. used to fit the model in each cross-validation round? iii. How many model "
            "fits does the grid search perform in total (not counting a final refit)? "
            "(f) i. Many documents in the data set are near-identical copies of each other, and a random train/test "
            "split puts copies on both sides. Name the problem and say how to avoid it. ii. A model scores 0.995 "
            "accuracy on the training set but only 0.79 on the test set. Name the problem and give one remedy."),
        "reference": {
            "a": "z = b + sum w x = -0.6 + 0.6*0.6 + 1.4*0.4 - 2.3*0.3 - 2.4*0.5 = -0.6 + 0.36 + 0.56 - 0.69 - 1.2 "
                 "= -1.57. P(sports | article) = 1 / (1 + e^1.57) = 0.172. Since 0.172 < 0.5, the predicted class is "
                 "politics.",
            "b": "Accuracy = (56 + 845 + 21) / 1000 = 922/1000 = 0.922. The most frequent class is Economy (870 "
                 "documents), so the baseline accuracy = 870/1000 = 0.87.",
            "c": "For Science: TP = 21, FP = 10 + 11 = 21, FN = 5 + 24 = 29. Precision = 21 / (21 + 21) = 21/42 = "
                 "0.5. Recall = 21 / 50 = 0.42. F1 = 2 * 0.5 * 0.42 / (0.5 + 0.42) = 0.42/0.92 = 0.457.",
            "d": "Macro-F1 = (0.96 + 0.72 + 0.457) / 3 = 2.137/3 = 0.712. It is much lower than the accuracy (0.922) "
                 "because macro-F1 weighs every class equally, while accuracy is dominated by the large Economy "
                 "class; the small classes (Science, Sports) have low F1 and pull the average down (class "
                 "imbalance).",
            "e": "i. Test set = 20% of 1500 = 300 documents (training set 1200). ii. In each 10-fold round the model "
                 "is fit on 9 of the 10 folds of the training set: 1200 * 0.9 = 1080 documents. iii. Combinations = "
                 "2 values of C * 3 n-gram ranges = 6; each is fit 10 times: 6 * 10 = 60 model fits.",
            "f": "i. Data leakage (duplicate leakage): copies of the same document in train and test make the test "
                 "score too optimistic. Avoid it by removing near-duplicates before splitting, or by a group split "
                 "that keeps all copies on the same side. ii. Overfitting: the model memorises the training set. "
                 "Remedy: stronger regularization (smaller C), fewer or simpler features, more training data, or a "
                 "simpler model.",
        },
    },
}


def tc(img, total, a="", b="", c="", d="", e="", f="", lost=None, got=None, note=""):
    if got is not None:
        scores = {p: got.get(p, POINTS[p]) for p in POINTS}
    else:
        scores = {p: POINTS[p] - (lost or {}).get(p, 0) for p in POINTS}
    assert abs(sum(scores.values()) - total) < 1e-9, (img, scores, total)
    return {"exam": "textclass", "id": f"TC-{img}", "photo": img, "question": "textclass",
            "professor_score": total, "part_scores": None,
            "parts": {"a": a, "b": b, "c": c, "d": d, "e": e, "f": f}, "note": note}


PAPERS_TC = [
    tc(8486, 2, lost={"a": 3, "b": 3, "c": 4, "d": 3, "e": 3, "f": 2},
       a="= 0.6",
       b="A = (TP + TN)/(TP + TN + FP + FN) => (883 + 870)/(1000 + ...) = 1753/1000 = 1.7",
       c="P = TP/(TP + FP) => 1000/(1000 + 42) = 1000/1042 = 0.96. F1 = 2 (Prec . Recall)/(Prec + recall) = 2.",
       d="",
       e="i. Test set -> 300; train => 1200. -> 30 documents. ii.",
       f="This is the data splitting on the train and test set. It depends on how the model is being split. "
         "There is a data leakage that is why the model accuracy has a higher score on the training set but lower "
         "on the test set."),
    tc(8487, 15, lost={"a": 1, "f": 4},
       a="z = sum wi xi + b = (0.6)(0.6) + (0.4)(1.4) + (0.3)(-2.3) + (0.5)(-2.4) - 0.6 = 0.36 + 0.56 - 0.69 - 1.2 - "
         "0.6. z = -1.57. P(sports | article) = 1/(1 + e^-z) = 1/(1 + e^1.57).",
       b="Accuracy = (56 + 845 + 21)/1000 = 922/1000 = 92.2%. Baseline accuracy = 870/1000 = 87%.",
       c="Precision = 21/50 = 0.42. Recall = 21/(21 + 21) = 0.5. F1 = 2 x (0.42)(0.5)/((0.42) + (0.5)) = "
         "2 x 0.21/0.92. F1 = 0.456",
       d="macro-F1 = (0.456 + 0.96 + 0.72)/3 = 0.712. It is much lower than the accuracy because of the class "
         "imbalance.",
       e="i. 1500 x 0.2 = 300 docs. ii. 1200 x 9/10 = 1080 docs. iii. C in {1, 10} => 2; n-gram in "
         "{(1,1),(1,2),(1,3)} => 3. Total comb = 2 x 3 = 6. So, for 10 fold, 6 x 10 = 60 fits.",
       f=""),
    tc(8488, 16, lost={"a": 2, "b": 2},
       a="dominant class is sports",
       b="Acc classifier = TP + TN / (TP + TN + FP + FN) = 922 + ...",
       c="P = TP/(TP + FP) = 21/(21 + (10 + 11)) = 0.5 | Recall = TP/(TP + FN) = 21/(21 + (5 + 24)) = 0.42. "
         "=> F1 = Precision . Recall / (Precision + Recall) = 0.228",
       d="macro F1 = (F1(economy) + F1(sports) + F1(science))/3 = 0.636 => much lower than accuracy because the "
         "data is imbalanced (Economy class dominates)",
       e="i. 300 documents in the test set. ii. every fold contains 120 documents, so 120 x 9 to fit the model in "
         "each round -> 1080 documents. iii. model fits = 10 x 3 = 30",
       f="i. data is noisy -> it contains duplicates (near identical copies). Solution: do preprocessing before "
         "fitting the model (remove duplicates). ii. high accuracy only on training set -> overfitting. Solution: "
         "use cross validation"),
    tc(8489, 7, lost={"b": 3, "c": 4, "d": 3, "e": 3},
       a="Score z = b + sum x.w = -0.6 + [(0.6 x 0.6) + (0.4 x 1.4) + (0.3 x -2.3) + (0.5 x -2.4)] = -0.6 + [0.36 + "
         "0.56 - 0.69 - 1.2] = -0.6 - 0.97 = -1.57. P(sports | article) =",
       b="accuracy = correct predictions / all predictions = TP/(TP + FP + TN + FN) =",
       c="Precision = TP/(TP + FP) = 21/(21 + ...). Recall = TP/(TP + FN) = 21/(21 + ...). F1 = 2PR/(P + R) =",
       d="Macro F1 is usually lower than accuracy because it tries to equalize the classes when there is an "
         "imbalance. Accuracy tends to favor the majority class than the minority class.",
       e="",
       f="i. The problem is that there is data leakage. It can be avoided by ensuring that the TF-IDF values are "
         "only fitted on the training data. Ensure that you also split the data into training set and a test set "
         "so as to prevent the model from overfitting later. ii. The model might be overfitting during training. "
         "This can be solved by using regularization techniques, reducing the number of epochs, simplifying the "
         "model."),
    tc(8490, 15, lost={"a": 2, "b": 1, "c": 2},
       a="z = sum x.w + b; old < 0.5 < new article; z < 0.5 < z.",
       b="A = (56 + 845 + 21) / all total numbers",
       c="TP FN -> recall, TN FP -> precision. P = TP/(TP + TN) => pred true. R = TP/(TN + FN) => how many finds "
         "from corrects. P = 21/50. R = 50 - 32 = 18/50. F1 = P.R.2/(P + R) = 21/50 . 18/50 . 2 / (21/50 + 18/50)",
       d="macro-F1 = (0.96 + 0.72)/2. macro-F1 is used for not balanced data (topic); accuracy not account "
         "balanced data. 1 -> 70%, 2 -> 10%, 2 -> 20%, gives equal weights.",
       e="y = 1500, tr = 80%, test = 20%, CV = 10 fold. 1. Documents => 6. 2. yes, in each cross validation they "
         "fit model (1,1) (1,2) (1,3) (2,1) (2,2) (2,3) for each layer. 3. 9",
       f="1. K should be chosen correct one; if ex we use K = 2 topics (animal, food, sport) -> 3 = K, so try to "
         "find flexible K topics. 2. overfitting. K should choose more correct one. Clean the data, don't use "
         "words which give nothing [it, I]."),
    tc(8491, 3, lost={"a": 2, "b": 2, "c": 3, "d": 3, "e": 3, "f": 4},
       a="b + sum TF-IDF x w = -0.6 + (0.6 . 0.6) + (0.4 . 1.4) + (0.3 + (-2.3)) + (0.5 . (-2.4))",
       b="Accuracy = (TP + TN)/(TP + TN + FP + FN). (56 + 845 + 21)/1000 = (77 + 845)/1000 = 922/1000 = 92.28",
       c="P = 21/50 = 0.4. R = TP/(TP + FN) = 21/(21 + 21) = 21/42 = 2. F1 = 2 . 0.4 . 2 / 2.4 = 0.8/2.4",
       d="",
       e="i. 0.2 x 1500 = in the test set. 0.8 x 1500",
       f="i. High K, choose a lower one."),
    tc(8492, 17, lost={"a": 1, "b": 2},
       a="z = b + sum x.w = -0.6 + (0.6 . 0.6 + 0.4 . 1.4 + 0.3 . (-2.3) + 0.5 . (-2.4)) = -0.6 + (0.36 + 0.56 - "
         "0.69 - 1.2) = -0.6 - 0.97 = -1.57. P = 1/(1 + e^-z) = 1/(1 + e^1.57) = 1/(1 + 0.45) = 1/1.45 = 0.69 > 0.5 "
         "(threshold), so sports",
       b="Acc = (56 + 845 + 21)/1000 = 922/1000 = 0.922",
       c="Precision = 21/(10 + 11 + 21) = 21/42 = 0.5. Recall = 21/(5 + 24 + 21) = 21/50 = 0.42. F1 = 2.P.R/(P + R) "
         "= 2 . 0.5 . 0.42/0.92 = 0.42/0.92 = 0.45",
       d="macro-F1 = (0.96 + 0.72 + 0.45)/3 = 2.13/3 = 0.71. micro-F1 is equal to accuracy, but macro is the avg of "
         "F1s. The cause can be there is noise on data.",
       e="1500 - 1200 train, 300 test (i). iii. 10 times. ii. yes, this is the meaning and application of CV: 90% "
         "train, 10% and it continues with passing the next 10%s, but doesn't count anything.",
       f="A model scores on training data shows that the model just learned by heart the data; it is almost 100% "
         "acc, it is not good, because from the acc of the test dataset we can see the model cannot show the same "
         "result for unseen dataset. So, the overfitting has happened, model learned too much. We can solve this "
         "problem with giving the different dataset or increase it (I mean more data), or changing the model type "
         "(more simple model maybe), doing hyperparameter tuning (changing parameters)."),
    tc(8493, 18, lost={"b": 2},
       a="z = b + sum x.w = -0.6 + 0.6 . 0.6 + 0.4 . 1.4 + 0.3 . (-2.3) + 0.5 . (-2.4) = -1.57. P(sports | article) "
         "= 1/(1 + e^-z) = 0.17 < 0.5 => politics",
       b="Accuracy = (TP + TN)/(TP + TN + FP + FN) ... (continued at the bottom of the page) Accuracy = (56 + 845 + "
         "21)/(80 + 870 + 50) = 0.92",
       c="Precision = TP/(TP + FP) = 21/(21 + 21) = 0.5. Recall = TP/(TP + FN) = 21/(21 + 29) = 0.42. F1 = 2 . "
         "Prec . Rec/(Prec + Rec) = 2 . 0.5 . 0.42/(0.5 + 0.42) = 0.42/0.92 = 0.46",
       d="F1 macro = (F1(science) + F1(economy) + F1(sports))/3 = (0.96 + 0.72 + 0.42/0.92)/3 = 0.71. 0.71 < 0.92 "
         "=> because macro accuracy weighs all 3 classes equally",
       e="i. 300 samples (20% of 1500). ii. 120 samples (10% of 80% of 1500). iii. 150 . (3/2) = 300",
       f="i. Problem: data leakage, Solution: deduplicate first. ii. Problem: overfitting, Solution: "
         "regularization"),
    tc(8494, 12, lost={"a": 2, "b": 1, "c": 1, "d": 3, "f": 1},
       a="z = 0.6 x 0.6 + 0.4 x 1.4 + 0.3 x (-2.3) + 0.5 x (-2.4) + (-0.6) = 0.36 + 0.56 - 0.69 - 1.2 - 0.6 = -1.57. "
         "(0.36 + 0.56)/1.57 = 0.58 (class is sport)",
       b="For accuracy, we consider only right ones. classifier accuracy = ((56 + 845 + 21)/1000) x 100 = 92.2%. "
         "Baseline accuracy = (870/1000) x 100 = 87% (predicts economy always which is most frequent class)",
       c="TP = 21. TN = 11 + 10 = 21. FP = 5 + 24 = 29. FN = 14 + 14 = 28. Prec = 21/(21 + 29) = 42%. Recall = "
         "21/(21 + 21) = 50%. F1 = 2 . 42 . 50/(50 + 42) = 45.6",
       d="(0.96 x 870 + 0.456 x 50 + 0.72 . 80)/1000 = (835.2 + 22.8 + 57.6)/1000 = 0.9156",
       e="i. test set contains 300 documents (20% of 1500). ii. test corpus is not used for fitting. iii. for each "
         "n-gram 10 models which makes 30 in total and for all models test C = {1, 2, 3, 4, ...} 10 times which "
         "makes 300 total.",
       f="i. The problem is called stratifying. We need to split train/test based on stratification on target so "
         "both labels appear both in train and test. ii. The model is overfitting and we can do some things to "
         "avoid it: 1. Adjust C (it penalizes large weights) 2. Less iterations. 3. Early stopping."),
    tc(8495, 15, got={"b": 2, "c": 2, "d": 2, "f": 3},
       a="z = b + sum x.w = -0.6 + 0.6 . 0.6 + 0.4 . 1.4 + 0.3 x (-2.3) + 0.5 x (-2.4) = -1.57. P(sports | article) "
         "= 1/2. 1.57 > 0.5 -> the predicted class is 1: sports",
       b="Accuracy = (TP + TN)/(TP + TN + FP + FN) = (56 + 845 + 21)/1000 = 0.922. Accuracy of baseline that "
         "predicts most freq class = 845/1000 = 0.845 (corrected to 870)",
       c="precision = TP/(TP + FP) = 21/(21 + 11 + 10) = 0.5. recall = TP/(TP + FN) = 21/(21 + 14 + 56 + 11 + 845) "
         "= 0.0222. F1 = 2 . P x R/(P + R) = 0.04",
       d="Macro F1 = (0.96 + 0.72 + 0.04)/3 = 0.57, it's much lower because it's the average and the class "
         "'science' has lower F1 compared to the others.",
       e="In the test set we used 300 documents and 1200 documents for training overall. In each cross validation "
         "round to fit the model we used 120 documents.",
       f="The problem is called Data Leakage: it's when even after split (train/test) our model has seen some of "
         "the test set documents in training. We can solve it by removing redundant documents in the "
         "preprocessing.",
       note="Red numbers without a minus sign: read as points awarded (b 2, c 2, d 2, f 3); a and e ticked."),
]
