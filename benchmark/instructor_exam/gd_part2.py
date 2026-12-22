"""
Exam Part II - Gradient descent for simple linear regression (10 points), one page per student.
Transcribed from the 19 photos sent on 2026-12-04 (IMG_8430 - IMG_8448; IMG_8443(1) and IMG_8444(1) are exact
duplicates). 17 papers. The whole question is on one page, so every photo is a complete answer.

The professor wrote the paper total (0-10) and a tick / X / (-1) next to each of the five items; no points per
item are printed. Rule confirmed by the user: tick = 2/2, (-1) = 1/2, X = 0 (items are 2 points each). IMG_8438 item 1 has
'(-1)' and an X; it counts as 0 so the items add up to the written total of 6. Item marks are left out
(total only) for IMG_8445, 8447 and 8448, where the marks do not give a clear split. So items are graded separately with 2 points each and
the grader's paper score (0-10) is compared with the professor's written total only.
Items 1-5 are stored as parts a-e. Student names are not stored.
"""

POINTS = {p: 2 for p in "abcde"}

QUESTIONS_GD = {
    "gd_slr": {
        "exam": "gd", "lecture": "Gradient descent", "max_points": 10, "points": POINTS,
        "text": (
            "Gradient descent for simple linear regression. Consider the two training observations (x1, y1) = (1, 3) "
            "and (x2, y2) = (2, 5). Using y_hat = w0 + w1 x, the mean squared error, w0(0) = 0, w1(0) = 0 and a "
            "learning rate eta = 0.05: "
            "(a) Write the partial derivatives dL/dw0 and dL/dw1 for this dataset. "
            "(b) Calculate both gradients at the initial weights and perform the first gradient-descent update. "
            "(c) Calculate the predictions, residuals, gradients and updated weights for the second iteration. "
            "(d) Calculate the MSE before the first update and after the first update. What does the change tell you "
            "about this gradient-descent step? "
            "(e) Explain what may happen if eta is too large, and why feature scaling can help gradient descent. "
            "Show the intermediate calculations; answers containing only the final weights won't be credited."),
        "reference": {
            "a": "L = (1/n) sum (yi - w0 - w1 xi)^2 with n = 2. dL/dw0 = -(2/n) sum (yi - y_hat_i) and "
                 "dL/dw1 = -(2/n) sum (yi - y_hat_i) xi. For this dataset: dL/dw0 = 2 w0 + 3 w1 - 8 and "
                 "dL/dw1 = 3 w0 + 5 w1 - 13.",
            "b": "At w0 = w1 = 0 the predictions are 0 and the residuals are 3 and 5. dL/dw0 = -(3 + 5) = -8, "
                 "dL/dw1 = -(3*1 + 5*2) = -13. Update w = w - eta * gradient: w0(1) = 0 - 0.05(-8) = 0.4, "
                 "w1(1) = 0 - 0.05(-13) = 0.65.",
            "c": "Predictions with w0 = 0.4, w1 = 0.65: y_hat1 = 1.05, y_hat2 = 1.7. Residuals: e1 = 3 - 1.05 = 1.95, "
                 "e2 = 5 - 1.7 = 3.3. Gradients: dL/dw0 = -(1.95 + 3.3) = -5.25, dL/dw1 = -(1.95*1 + 3.3*2) = -8.55. "
                 "Updated weights: w0(2) = 0.4 + 0.05*5.25 = 0.6625, w1(2) = 0.65 + 0.05*8.55 = 1.0775.",
            "d": "MSE before the first update = (3^2 + 5^2)/2 = 17. MSE after the first update = (1.95^2 + 3.3^2)/2 = "
                 "7.35. The MSE decreased, so the step moved the weights towards the minimum of the loss; the "
                 "learning rate is small enough for the loss to go down.",
            "e": "If eta is too large the updates overshoot the minimum: the loss oscillates or even increases and "
                 "gradient descent diverges instead of converging. Feature scaling puts the features on similar "
                 "scales, so the loss contours are rounder instead of long narrow valleys; the gradient points more "
                 "directly at the minimum, one learning rate suits all weights, and gradient descent converges "
                 "faster and more stably.",
        },
    },
}


MARK = {"V": 2, "h": 1, "X": 0}  # professor's rule (user, 2026-12-04): tick = 2/2, (-1) = 1/2, X = 0


def gd(img, total, a="", b="", c="", d="", e="", note="", marks=None):
    """marks: one letter per item 1-5 (V tick, h (-1), X cross); None = item marks unclear (total only)."""
    part_scores = None
    if marks is not None:
        part_scores = {p: MARK[m] for p, m in zip("abcde", marks)}
        assert sum(part_scores.values()) == total, (img, marks, total)
    return {"exam": "gd", "id": f"GD-{img}", "photo": img, "question": "gd_slr", "professor_score": total,
            "part_scores": part_scores, "parts": {"a": a, "b": b, "c": c, "d": d, "e": e}, "note": note}


PAPERS_GD = [
    gd(8430, 6, marks="XVVVX",
       a="dL/dw0 = 2w0 + 3w1 - 8; dL/dw1 = 3w0 + 5w1 - 13",
       b="dL/dw0 = -8, dL/dw1 = -13. w0(1) = 0 - 0.05(-8) = 0.4; w1(1) = 0 - 0.05(-13) = 0.65",
       c="y_hat1 = 0.4 + 0.65 = 1.05; y_hat2 = 0.4 + 2(0.65) = 1.7. e1 = 3 - 1.05 = 1.95, e2 = 5 - 1.7 = 3.3. "
         "dL/dw0 = -5.25, dL/dw1 = -8.55. w0(2) = 0.4 + 0.05(5.25) = 0.6625; w1(2) = 0.65 + 0.05(8.55) = 1.078",
       d="MSE before = (3^2 + 5^2)/2 = 17; after = (1.95^2 + 3.3^2)/2 = 7.34. MSE decrease, indicating that the "
         "gradient-descent step improves the model.",
       e="", note="Item 1 marked X, item 5 not answered (X)."),
    gd(8431, 0, marks="XXXXX",
       a="dL/dw0 = 2, dL/dw1 = 0",
       b="initial weights = (3-0)/(1-0) = 3; first gradient descent = (5-3)/(2-1) = 2/1 = 2",
       d="MSE before the first update: error = 1, 3 -> (1^2 + 3^2)/2 = 10/2 = 5. MSE after the first update: "
         "error = 1, 2 -> (1^2 + 2^2)/2 = 5/2 = 2.5"),
    gd(8432, 5, marks="VhXXV",
       a="L(w0,w1) = MSE = sum (y - w0 - w1 x)^2 / n. dL/dw0 = -(2/n) sum (yi - w0 - w1 xi); dL/dw1 = -(2/n) sum "
         "(yi - w0 - w1 xi) xi. With sum xi = 3, sum yi = 8, sum xi^2 = 5: dL/dw1 = -(2/n) sum yi + (2/n) w0 + "
         "(2/n) w1 sum xi^2 = -8 + w0 + 5 w1; dL/dw0 = -(2/n) sum yi + (2/n) w0 + (2/n) w1 sum xi = -8 + w0 + 3 w1",
       b="w(t+1) = w(t) - eta dL/dw. w0(1) = 0 - 0.05(-8 + 0 + 0) = 0.4; w1(1) = 0 - 0.05(-8 + 0 + 0) = 0.4",
       c="y_hat = 0.4 + 0.4x; y_hat1 = 0.8; y_hat2 = 1.2; e1 = 3 - 0.8 = 2.2; e2 = 5 - 1.2 = 3.8. w0(2) = 0.4 - "
         "0.05(-8 + 0.4 + 3x0.4) = 0.4 - 0.05(-6.4) = 0.72; w1(2) = 0.4 - 0.05(-8 + 0.4 + 5x0.4) = 0.68",
       d="MSE = sum (y - y_hat)^2 / n. Before 1st update: (2.2x2.2 + 3.8x3.8)/2. After 1st update: y_hat = 0.72 + "
         "0.68x, y_hat1 = 1.4, y_hat2 = 2.08, MSE = (1.6^2 + 2.9^2)/2. Point is MSE will decrease after gradient "
         "updates.",
       e="If eta too large: values will overshoot & skip the minimum (won't converge). Feature scaling can help GD "
         "because weight values will be on same/close scale and so GD will converge faster.",
       note="Marks: 1 tick, 2 (-1), 3-4 X, 5 tick."),
    gd(8433, 8, marks="VVhhV",
       a="dL/dw0 = -(2/n) sum (yi - y_hat_i); dL/dw1 = -(2/n) sum (yi - y_hat_i) xi",
       b="w0(0) = 0, w1(0) = 0, eta = 0.05. x_bar = 3/2, y_bar = 8/2 = 4. dL/dw0 = -(2/2)(3+5) = -8; dL/dw1 = "
         "-(2/2)(3x1 + 5x2) = -13. w(t+1) = w(t) - eta grad L(w(t)) = 0 - 0.05(-8); w' = 0.4, w0 = 0. y_hat = 0 + "
         "0.4(x), y_hat1 = 0.4",
       c="w2 = w' - 0.05 grad L(w') = 0.4 - 0.05(-13) = 1.05; w2 = 1.05, w' = 0.4. y_hat2 = 0.4 + 1.05(2) = 2.5. "
         "Table: x 1, 2; y 3, 5; y_hat 0.4, 2.5; e 2.6, 2.5",
       d="MSE before update = ((3-0)^2 + (5-0)^2)/2 = 17. MSE after update = ((3-1.05)^2 + (5-2.5)^2)/2 = 5.026. "
         "MSE is reduced after gradient descent.",
       e="If learning rate (eta) is too large, the loss function may not find the global or local minimum, it will "
         "only oscillate so it will not converge. Feature scaling can make all the data points similar so it is "
         "easier for the calculation and gradient descent.",
       note="Marks: 1-2 tick, 3 (-1), 4 (-1), 5 tick."),
    gd(8434, 5, marks="VhXXV",
       a="y_hat = y - (w0 + w1 x1); eta = 0.05; n = 2. dL/dw0 = (2/n) sum (yi - y_hat); dL/dw1 = (2/n) sum "
         "(yi - y_hat) xi",
       b="(2/2)(3+5) = -8; (2/2)(1x3 + 2x5) = -13",
       c="Residual: ei = yi - y_hat",
       d="MSE = sum (yi - y_hat)^2",
       e="Feature scaling can make the whole process faster because we can reach convergence sooner if the features "
         "are scaled. eta is the learning rate and if it is too large we may never reach convergence because we jump "
         "over the minimum point.",
       note="Total written 4, corrected to 5. Marks: 1 tick, 2 (-1), 3-4 X, 5 tick."),
    gd(8437, 10, marks="VVVVV",
       a="MSE = (1/n) sum (yi - y_hat)^2 = (1/n) sum (yi - w0 - w1 xi)^2. dL/dw1 = -(2/n) sum (yi - w0 - w1 xi) xi; "
         "dL/dw0 = -(2/n) sum (yi - w0 - w1 xi)",
       b="Table: x = 1, y = 3, y_hat = 0, e = 3, e*x = 3; x = 2, y = 5, y_hat = 0, e = 5, e*x = 10. dL/dw1 = "
         "-(2/2)(3+10) = -13; dL/dw0 = -(2/2)(3+5) = -8. w0(1) = w0(0) - 0.05(-8) = 0.4; w1(1) = w1(0) - 0.05(-13) "
         "= 0.65",
       c="y_hat = 0.4 + 0.65x. Table: x = 1: y_hat 1.05, e 1.95, e*x 1.95; x = 2: y_hat 1.7, e 3.3, e*x 6.6. "
         "dL/dw1 = -(2/2)(1.95 + 6.6) = -8.55; dL/dw0 = -(2/2)(1.95 + 3.3) = -5.26. w1(2) = 0.65 - 0.05(-8.55) = "
         "1.0775; w0(2) = 0.4 - 0.05(-5.26) = 0.663. y_hat = 0.663 + 1.0775x",
       d="MSE before the first update 1/2 (3^2 + 5^2) = 17. MSE after the first update 1/2 ((3 - 1.05)^2 + "
         "(5 - 1.7)^2) = 7.35. After the first update MSE is decreased, so we stepped in a good direction and "
         "gradient descent will converge and find the minimum of the convex loss function.",
       e="If eta is too large the gradient descent may not converge. Without scaling gradient descent needs many "
         "steps because the surface will be a long narrow valley; after standardization gradient descent needs less "
         "steps, finding the minimum will be easier."),
    gd(8438, 6, marks="XVXVV",
       a="dL/dw0 = -(2/n) sum (yi - y_hat). dL/dw0 = -(2/2)(3+5) = -(2/2) 8 = -8; dL/dw1 = -(2/2)(3x1 + 5x2) = "
         "-(2/2)(3+10) = -(2/2) 13 = -13",
       b="w0(1) = 0 - 0.05(-8) = 0.40; w1(1) = 0 - 0.05(-13) = 0.65. w(t+1) = w(t) - eta grad L(w(t))",
       c="w0 = 0.40 - 0.05 x 0.40 = -1.6; w1 = 0.65 - 0.05 x 0.65 = -2.6. y_hat = -1.6 + (-2.6)x. residuals "
         "(yi - y_hat_i) = 3 - (-4.2) = 7.2; 5 - (-6.8) = 11.8. RSS = sum (yi - y_hat_i)^2",
       d="MSE = (1/n) RSS",
       e="If eta (learning rate) is too large then diverges. Feature scaling helps because then it's round and "
         "needs less steps (decrease steps).",
       note="Marks: 1 (-1) X, 2 tick, 3 X, 4 tick, 5 tick (adds to 7 with 2 points per item; total written 6)."),
    gd(8439, 8, marks="VVVXV",
       a="dL/dw0 = -(2/n) sum (y - y_hat); dL/dw1 = -(2/n) sum (y - y_hat) xi. w(t+1) = w(t) - eta grad L(w(t)), "
         "w0(0) = 0, w1(0) = 0, eta = 0.05, MSE = (1/n) RSS",
       b="dL/dw0 = -(2/2)(3+5) = -1 x 8 = -8; dL/dw1 = -(2/2)(1x3 + 2x5) = -1 x 13 = -13. w0 = 0 - 0.05(-8) = 0.40; "
         "w1 = 0 - 0.05(-13) = 0.65",
       c="Residuals y - y_hat: y_hat = 0.40 + 0.65x1 = 1.05 -> 3 - 1.05 = 1.95; y_hat = 0.40 + 0.65x2 = 1.7 -> "
         "5 - 1.7 = 4.3. w(t+1) = 0.40 - 0.05 x 0.40 = -1.2. RSS: (y - y_hat)^2: 1.95^2, 4.3^2",
       d="MSE: 1.95^2 / 2, 4.3^2 / 2",
       e="If eta is too large it diverges. If it is small: slow. If not small and not large: oscillates (e.g. 0.8). "
         "Feature scaling can help gradient descent because it helps to do it with much less steps.",
       note="Marks: 1-3 tick, 4 X, 5 tick."),
    gd(8440, 8, marks="XVVVV",
       a="dL/dw0 = -(2/2)(3+5) = -(2/2)(8) = -8; dL/dw1 = -(2/2)((3x1) + (5x2)) = -(2/2)(13) = -13",
       b="0 - (-8 x 0.05) = +8x5/100 = +40/100 = +0.4; 0 - (-13 x 0.05) = +13x5/100 = +0.65",
       c="y_hat = w0 + w1 x = +0.4 + 0.65x; +0.4 + 0.65(1) = +1.05; +0.4 + 0.65(2) = 2.6",
       d="MSE before = sum (yi - y_hat)^2 / n = ((3-0)^2 + (5-0)^2)/2 = (9+25)/2 = 34/2 = 17. After = "
         "((3 - 1.05)^2 + (5 - 2.6)^2)/2",
       e="If eta is too large, the model might diverge and 'jump' the global minimum (since its steps downwards are "
         "too large). Feature scaling ensures the valley isn't narrow & deep but well rounded, which will lead to "
         "fewer & 'smoother' iterations. Hence less steps for the descent.",
       note="Marks: 1 X, 2-5 tick."),
    gd(8441, 4, marks="VXXXV",
       a="dL/dw0 = -2 sum (x - x_hat); dL/dw1 = -2 x sum (x - x_hat)",
       b="w(t+1) = w(t) + eta grad L(w(t)) = (1 - 2 eta) x: (1 - 2(0.05))(1) = 0.9; (1 - 2(0.05))(2) = 1.8. "
         "w1(0) = 0, w0(0) = 0: 0 - 0.9(0) = 0; 0 - 1.8(0) = 0",
       c="x_bar = 1.5, y_bar = 4; sum (x - x_bar)^2 = 0.5; sum (x - x_bar)(y - y_bar) = 1; w1 = 1/0.5 = 2; w0 = "
         "y_bar - w1 x_bar = 4 - (2)(1.5) = 1; y_hat = 1 + 2x. e = 3 - (1 + 2(1)) = 0; e = 5 - (1 + 2(2)) = 0. "
         "Residuals = 0, 0. RSS = sum e^2 = 0, MSE = RSS/n = 0/2 = 0",
       d="The gradient descent step doesn't change, meaning it might be a slow convergence because the learning rate "
         "is too small.",
       e="If eta is too large it will diverge; feature scaling can help by scaling features so gradient descent can "
         "effectively converge to the local/global minimum.",
       note="Marks: 1 tick, 2-4 X, 5 tick."),
    gd(8442, 4, marks="XVXXV",
       a="x_bar = 1.5, y_bar = 4. w1 = sum (xi - x_bar)(yi - y_bar) / sum (xi - x_bar)^2 = (-0.5 x (-1) + 0.5 x 1) / "
         "((-0.5)^2 + 0.5^2) = 1/0.5 = 2 => w1 = 2; w0 = y_bar - w1 x_bar = 4 - 2 x 1.5 = 1 => w0 = 1",
       b="w0(0) = 0, w1(0) = 0; y_hat = w0 + w1 x; y_hat1 = 0 + 0x1 = 0; y_hat2 = 0 + 0x2 = 0. Residuals yi - y_hat: "
         "3 - 0 = 3, 5 - 0 = 5. Gradient for intercept: G0 = -(2/m) sum ei = -(2/2) x (3+5) => G0 = -8. Gradient for "
         "slope: G1 = -(2/m) sum ei xi = -(2/2) x (3x1 + 5x2) = -1 x (3 + 10) => G1 = -13",
       c="w(t+1) = w(t) - eta grad L(w(t)). y_hat1 = w0 + w1 x1 = -8 + -13 x 1 = -21; y_hat2 = -8 + -13 x 2 = -34. "
         "residual e = yi - y_hat: e1 = 3 + 21 = 24; e2 = 5 + 34 = 39. Gradient for intercept G0 = -(2/2)(24 + 39) = "
         "-63; gradient for slope G1 = -1 x ((24 x 1) + (39 x 2)) = -102",
       d="Before update: MSE = (1/m) sum ei^2 = 1/2 (3^2 + 5^2) = 17. After update: MSE = 1/2 (24^2 + 39^2)",
       e="If eta is too large the convergence might be slower; feature scaling helps optimize the loss function to "
         "reach convergence too fast. Without feature scaling gradient descent may zigzag making convergence slower.",
       note="Marks: 1 X, 2 tick, 3 crossed, 4 X, 5 tick."),
    gd(8443, 4, marks="VXXXV",
       a="x = [1, 2], y = [3, 5], x_bar = 1.5, y_bar = 4. dL/dw0 = -(2/n) sum (yi - y_bar)^2 = -(2/2)[(3-4)^2 + "
         "(5-4)^2] = -1(1+1) = -2. dL/dw1 = -(2/n) sum (yi - y_bar)^2 xi = -(2/2)[(3-4)^2(1) + (5-4)^2(2)] = "
         "-1[1+2] = -3",
       b="w1 = sum xi yi / sum xi^2 = (2+15)/5 = 17/5; w(1) = w0 - eta grad L = w0(1 - eta w0) = -2(1 - 0.05 x 2) = "
         "-2(1 + 0.1) = -2; w0 = 0; w0 = 4 - (-2 x 1.5) = 7.75",
       c="y_hat = w0 + w1 x = 3.75 - 2x; residuals = yi - y_hat_i; y_hat = 3.75 - 2 x 2 = -0.25",
       d="The steps of gradient descent will change after the update because the x will increase the update step.",
       e="If eta is too large it can divergence and the model can not converge, overfitting.",
       note="Marks: 1 tick, 2-4 X, 5 tick."),
    gd(8444, 2, marks="XXXXV",
       d="MSE before the first update: MSE = 2.5/2 = 1.25. MSE = RSS/n, RSS = residual sum of squares, RSS = 2.5. "
         "W_new = W_current - 0.05 - W_current",
       e="If eta is too large it may optimize faster, BUT it may skip some best values. So the optimization quality "
         "is not guaranteed to be well. That's why we should select an eta between small and large. We can select "
         "eta by checking the result and then trying with another eta and find best eta. Feature scaling can help "
         "gradient descent because it makes values easy to compromise, also it prevents overfitting.",
       note="Only scratch work (x - x_bar, y - y_bar) for items 1-3. Marks: 1-4 X, 5 tick."),
    gd(8445, 4,
       a="dL/dw0 = (1/n) sum (y - y_hat)^2; dL/dw1 = (-1/n) sum (y - y_hat)^2 x. (Also: w1 = sum (x - x_bar)(y - "
         "y_bar) / sum (x - x_bar)^2 = (-0.5 x -1 + 0.5 x 1) / (-0.5 x 0.5) = -6; w0 = y_bar - w1 x_bar = "
         "4 - (-6 x 1.5) = 13; y_hat = 13 - 6x)",
       b="w0(1) = w0(0) - 0.05 x dL(w0(0)) = 0 - 0.05 x 1 = -0.05; w1(1) = w1(0) - 0.05 x dL(w1(0)) = "
         "0 - 0.05 x 0 = 0",
       c="w0(2) = w0(1) - 0.05 x dL(w0(1)) = -0.05 - 0.05 x 1 = -0.1; w1(2) = 0 - 0.05 x 0 = 0. pred: y_hat = "
         "-0.1 + 0. residuals: y - y_hat, RSS = sum y - y_hat",
       d="MSE = RSS/n",
       e="If eta is too large, gradient descent may never find the optimal minimum. Feature scaling helps because "
         "the descent will not oscillate between large numbers, since every feature uses the same scale.",
       note="Item 1 boxed in red, items 2-4 X, item 5 tick."),
    gd(8446, 10, marks="VVVVV",
       a="dL/dw0 = -(2/m) sum (yi - y_hat_i); dL/dw1 = -(2/m) sum (yi - y_hat_i) xi",
       b="dL/dw0 = -(2/2) sum yi = -1 x (3+5) = -8; dL/dw1 = -(2/2) sum yi xi = -1(1x3 + 2x5) = -13. w0(0) = 0, "
         "w1(0) = 0. w0(1) = w0(0) - eta grad L = 0 - (0.05 x (-8)) = 0.4; w1(1) = 0 - 0.05 x (-13) = 0.65",
       c="y_hat = 0.4 + 0.65x; y_hat1 = 0.4 + 0.65 x 1 = 1.05; y_hat2 = 0.4 + 0.65 x 2 = 1.7; e1 = y1 - y_hat1 = "
         "3 - 1.05 = 1.95; e2 = 5 - 1.7 = 3.3. dL/dw0(1) = -(2/2) sum ei = -1(e1 + e2) = -5.25; dL/dw1(1) = "
         "-1(e1 x1 + e2 x2) = -8.55. w0(2) = w0(1) - eta grad L = 0.4 - 0.05(-5.25) = 0.67; w1(2) = 0.65 - "
         "0.05(-8.55) = 1.07. y_hat = 0.67 + 1.07x; y_hat1 = 1.74; y_hat2 = 2.81; e1 = 1.26; e2 = 2.19; RSS = 6.38, "
         "MSE = 3.19",
       d="RSS = sum e^2 = (1.95)^2 + (3.3)^2 = 14.69; MSE = RSS/m = 14.69/2 = 7.34. This tells us MSE is decreasing "
         "and the errors are less and the gradient-descent step is converging to a minimum.",
       e="If eta is too large the model will diverge and bounce to explosion. Feature scaling makes all weights "
         "logical and makes gradient descent decrease."),
    gd(8447, 2,
       a="dL/dw0 = -(2/m)(y - y_hat)^2, dL/dw1 = -(2/m)(y - y_hat) xi: -6/4, -10/4; -6/4, -20/4",
       b="w(t+1) = w(t) - eta grad L(w(t)); w(1) = 0 - 0.05(-1w); w = 0.05; w1(1) = w1 - 0.05(-3) = 0 + 0.15 = 0.15",
       c="Prediction y_hat = 3, Residual = y - y_hat = 5 - 0 = 5, gradient = 0.05, 0.15",
       d="MSE = 1/n (y - y_hat)^2 = 1/4 (3 - 0)^2 = 3/4, MSE = 1/4 (5 - 0)^2 = 25/4",
       e="Features on different scale stretches the loss surface into narrow valley.",
       note="Whole page crossed through; no per-item marks."),
    gd(8448, 4,
       a="MSE error = (1/n) sum (yi - y_hat_i)^2, n = 2. dL/dw0 = -(2/n) sum (yi - w0 - w1 x)^2; dL/dw1 = "
         "-(2/n) sum (yi - w0 - w1 x)^2 xi",
       b="y_hat1 = 0 + 0x1 = 0; y_hat2 = 0 + 0x2 = 0. dL/dw0(0) = -(2/2)((3-0)^2 + (5-0)^2) = -1(9 + 25) = -36; "
         "dL/dw1(0) = -(2/2)((3-0)^2 x 1 + (5-0)^2 x 2) = -1(9 + 50) = -59. w0(1) = 0 - 0.05(-36) = 1.8; w1(1) = "
         "0 - 0.05(-59) = 2.95",
       c="predictions: y_hat1 = 1.8 + 2.95 x 1 = 4.75; y_hat2 = 1.8 + 2.95 x 2 = 7.7. residuals: e1 = 3 - 4.75 = "
         "-1.75, e2 = 5 - 7.7 = -2.7. gradients: dL/dw0(1) = -(2/2)((3 - 4.75)^2 + (5 - 7.7)^2) = -1(3.0625 + 7.29) "
         "= -10.3525; dL/dw1(1) = -1((-1.75)^2 x 1 + (-2.7)^2 x 2) = -17.6425. weight update: w0(2) = 1.8 - "
         "0.05(-10.3525) = 2.318; w1(2) = 2.95 - 0.05(-17.6425) = 3.832",
       d="MSE before first update: MSE = 1/2 ((3-0)^2 + (5-0)^2) = 1/2 (9 + 25) = 36/2 = 18. MSE after: 1/2 "
         "((3 - 4.75)^2 + (5 - 7.7)^2) = 1/2 ((-1.75)^2 + (-2.7)^2) = 5.176. The MSE decreased after the first "
         "step so the gradient descent stepped into the right direction.",
       e="If eta is too large it diverges and doesn't reach the minimum (eta > 1), or it oscillates but eventually "
         "reaches the minimum (eta = 0.8 for example, 0.5 < eta < 1). Without feature scaling, the loss surface "
         "becomes elongated, because the variables' scales are very different from each other. In this case the GD "
         "number of steps will dramatically increase. That's why it is advised to do feature scaling before GD.",
       note="Marks: 1 tick, 2-3 X, 4 tick; items 2-4 crossed through."),
]
