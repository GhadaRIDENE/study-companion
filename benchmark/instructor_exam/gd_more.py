"""
More gradient-descent papers (same question and rules as gd_part2.py), transcribed from the 20 photos sent on
2026-12-06 (zip of photos, IMG_8509 - IMG_8528), one page per student. Student names are not stored.

The professor's written total (0-10) is the score compared with the graders. Item marks (tick = 2, (-1) = 1, X = 0)
are stored only where they add up to the written total; otherwise marks=None (total only), as in gd_part2.py.
Left out: IMG_8518 (no total written on the page, ticks on items 1-4 only).
These papers were graded after the number check was fixed (2026-12-05): they are part of its test set.
"""

from gd_part2 import gd

PAPERS_GD_MORE = [
    gd(8509, 4,
       a="dL/dw0 = -2 sum (yi - w0 - w1 xi), here -2 . 8 = -16. dL/dw1 = -2 sum (yi - w0 - w1 xi) xi = -2 . (3 + 10) "
         "= -26",
       b="w0(1) = w0(0) - eta dL/dw0 = 0 + 0.05 . 16 = 0.8. w1(1) = w1(0) - eta dL/dw1 = 0 + 0.05 . 26 = 1.3",
       c="y_hat1(1) = 0.8 + 1.3 = 2.1, y_hat2(1) = 0.8 + 2 . 1.3 = 3.4. e1 = 0.9, e2 = 1.6. w0(2) = 0.8 - 0.05 . (-2) . "
         "(0.9 + 1.6) = 1.05. w1(2) = 1.3 - 0.05 . (-2) . (0.9 + 3.2) = 1.3 + 0.41 = 1.71",
       d="e1(0) = 3, e2(0) = 5. MSE1 = (9 + 25)/2 = 17. MSE2 = (0.81 + 2.56)/2 = 1.3205. That the descent didn't "
         "overshoot, it will likely converge.",
       e="The descent can diverge by jumping too far away from the slope if eta is too large. Since the units of "
         "measurement, when differing in scale, create a loss landscape where there are elongated valleys, the "
         "'bigger' dimension would cause larger units to matter more in the optimization. Feature scaling would "
         "'even' things out."),
    gd(8510, 2, marks="XXXXV",
       a="dL/dw0 = 0, dL/dw1 = 0",
       b="",
       c="y_hat1 = w0 + w1 x1 = 0 + 0 . 1 = 0, y_hat2 = w0 + w1 x2 = 0 + 0 . 2 = 0. e1 = y1 - y_hat1 = 3 - 0 = 3, "
         "e2 = y2 - y_hat2 = 5 - 0 = 5. w(1) = w - eta dL(w)",
       d="MSE = (1/n) sum (yi - y_hat_i)^2 => 1/2 . ((3 - 0)^2 + (5 - 0)) = 18",
       e="If eta is too large then the model can overturn or diverge, which means that it won't find the local "
         "minimum. Feature scaling can help gradient descent because the different features will have the same "
         "influence independently of their range."),
    gd(8511, 8,
       a="dL/dw0 = -(2/n) sum (yi - y_hat_i). dL/dw1 = -(2/n) sum (yi - y_hat_i) xi",
       b="y_hat1 = 0, y_hat2 = 0. dL/dw0 = -(3 + 5) = -8, dL/dw1 = -(1 . 3 + 2 . 5) = -13. w0(1) = w0(0) - eta dL/dw0 "
         "= 0 - 0.05 . (-8) = 0.4. w1(1) = w1(0) - eta dL/dw1 = 0 - 0.05 (-13) = 0.65",
       c="y_hat1(1) = 0.4 + 0.65 . 1 = 1.05, y_hat2(1) = 0.4 + 0.65 . 2 = 1.7. y1 - y_hat1 = 3 - 1.05 = 1.95, "
         "y2 - y_hat2 = 5 - 1.7 = 3.3. dL/dw0(1) = -(1.95 + 3.3) = -5.25, dL/dw1(1) = -(1.95 + 2 . 3.3) = -8.55. "
         "w0(2) = 0.4 - (0.05 (-5.25)) = 0.6625. w1(2) = 0.65 - (0.05 (-8.55)) = 0.65 + 0.4275 = 1.0775",
       d="1/2 ((1.95)^2 + (3.3)^2) = 1/2 (3.8025 + 10.89) = 7.34625 = MSE(1). y_hat1(2) = 0.6625 + 1.0775 . 1 = 1.74, "
         "y_hat2(2) = 0.6625 + 1.0775 . 2 = 2.8175. y1 - y_hat1 = 1.26, y2 - y_hat2 = 2.1825. 1/2 (1.26^2 + 2.1825^2) "
         "= 3.17545 = MSE(2). The error is smaller, so the descent has increased the model's performance. The "
         "learning rate is a good choice.",
       e="It might diverge (if eta > 1) and the minima will not be found. Too big steps. Feature scaling: it puts "
         "the features into the same scale, thus widening the narrow valleys for the descent. It will make the "
         "descent more balanced, making the training faster and the result better."),
    gd(8512, 5,
       a="dL/dw0 = -2 sum (yi - w0 - w1 xi). dL/dw1 = -2 sum (yi - w0 - w1 xi) xi",
       b="init: -2 sum (yi - 0 - 0) = -16 (3 + 5 = 8). -2 sum (yi - 0 - 0) xi = -26 (3 . 1 + 2 . 5 = 13). "
         "w0(1) = w0(0) - eta grad L = 0 - 0.05 . (-16) = 16/20 = 0.8. w1(1) = 0 - 0.05 . (-26) = 26/20 = 1.3",
       c="y_hat1(1) = w0(1) + w1(1) x1 = 0.8 + 1.3 x 1 = 2.1. y_hat2(1) = 0.8 + 1.3 x 2 = 3.4. residuals: "
         "e1 = 3 - 2.1 = 0.9, e2 = 5 - 3.4 = 1.6",
       d="step 0: (yi - y_hat_i)^2 = 9 and 25; step 1: 81/100 and 256/100. MSE(step 1) = (0.81 + 2.56)/2 = 3.37/2 = "
         "1.685. MSE(step 0) = (9 + 25)/2 = 17 (it converges). MSE decreased, this step got closer to the minimum. "
         "The value of eta seems to be okay.",
       e="A too large eta can make steps 'overshoot' the minimum, which leads to the process never converging. "
         "Feature scaling makes the curve ellipses around the minimum more circular, which will help the process "
         "converge in much less steps (eliminates / reduces narrow valleys)."),
    gd(8513, 6, marks="XVVVX",
       a="(x1, y1) = (1, 3), (x2, y2) = (2, 5), y_hat = w0 + w1 x, w0(0) = 0, w1(0) = 0, eta = 0.05. "
         "dL/dw0 = 2 w0 + 3 w1 - 8. dL/dw1 = 3 w0 + 5 w1 - 13",
       b="dL/dw0 = -8, dL/dw1 = -13. w0(1) = 0 - 0.05 (-8) = 0.4. w1(1) = 0 - 0.05 (-13) = 0.65",
       c="y_hat1 = 0.4 + 0.65 = 1.05, y_hat2 = 0.4 + 2 (0.65) = 1.7. e1 = 3 - 1.05 = 1.95, e2 = 5 - 1.7 = 3.3. "
         "dL/dw0 = -5.25, dL/dw1 = -8.55. w0(2) = 0.4 + 0.05 (5.25) = 0.6625. w1(2) = 0.65 + 0.05 (8.55) = 1.078",
       d="MSE before = (3^2 + 5^2)/2 = 17. After = (1.95^2 + 3.3^2)/2 = 7.34. MSE decrease, indicating that the "
         "gradient-descent step improves the model.",
       e=""),
    gd(8514, 0, marks="XXXXX",
       a="dL/dw0 = 2, dL/dw1 = 0",
       b="initial weights = (3 - 0)/(1 - 0) = 3. first gradient descent = (5 - 3)/(2 - 1) = 2/1 = 2",
       c="",
       d="MSE before the first update: error = 1, 3 -> (1^2 + 3^2)/2 = 10/2 = 5. MSE after the first update: "
         "error = 1, 2 -> (1^2 + 2^2)/2 = 5/2 = 2.5",
       e=""),
    gd(8515, 8, marks="VVhhV",
       a="For mean squared error, dL/dw0 = -(2/n) sum (yi - y_hat_i). dL/dw1 = -(2/n) sum (yi - y_hat_i) xi",
       b="w0(0) = 0, w1(0) = 0, eta = 0.05. x_bar = 3/2, y_bar = 8/2 = 4. dL/dw0 = -(2/2)(3 + 5) = -8. dL/dw1 = "
         "-(2/2)(3 . 1 + 5 . 2) = -13. w(t+1) = w(t) - eta grad L(t) = 0 - 0.05 (-8): w1 = 0.4, w0 = 0",
       c="y_hat1 = 0 + 0.4 (1) = 0.4. w2 = w1 - 0.05 grad L(w1) = 0.4 - 0.05 (-13) = 1.05, w1 = 0.4. y_hat2 = 0.4 + "
         "1.05 (2) = 2.5. Table: x 1, 2; y 3, 5; y_hat 0.4, 2.5; e 2.6, 2.5",
       d="MSE before update = ((3 - 0)^2 + (5 - 0)^2)/2 = 17. MSE after update = ((3 - 1.05)^2 + (5 - 2.5)^2)/2 = "
         "5.026. MSE is reduced after gradient descent.",
       e="If learning rate (eta) is too large, the loss function may not find the global or local minimum; it will "
         "only oscillate, so it will not converge. Feature scaling can make all the data points similar so it is "
         "easier for the calculation and gradient descent."),
    gd(8516, 2, marks="XXXXV",
       a="MSE = (1^2 + 2^2)/2 = 5/2 = 2.5. dL/dw0 =",
       b="w(t+1) = w(t) - eta L(w(t))",
       c="ei = yi - y_hat_i =",
       d="MSE = (1^2 + 2^2)/2 = 5/2 = 2.5",
       e="If eta is too large it will oscillate. Feature scaling can help reducing the ..."),
    gd(8517, 5, marks="VhXXV",
       a="y_hat = y - (w0 + w1 x1), eta = 0.05, n = 2. dL/dw0 = (2/n) sum (yi - y_hat). dL/dw1 = (2/n) sum "
         "(yi - y_hat) xi",
       b="(2/2)(3 + 5) = -8. (2/2)(1 . 3 + 2 . 5) = -13",
       c="Residual: ei = y1 - y_hat",
       d="MSE = sum (yi - y_hat)^2",
       e="Feature scaling can make the whole process faster because we can reach convergence sooner if the features "
         "are scaled. eta is the learning rate and if it is too large we may never reach convergence because we "
         "jump over the minimum point."),
    gd(8519, 6, marks="XVXVV",
       a="dL/dw0 = -(2/2)(3 + 5) = -(2/2) . 8 = -8. dL/dw1 = -(2/2)(3 . 1 + 5 . 2) = -(2/2)(3 + 10) = -(2/2) . 13 = "
         "-13. dL/dw0 = -(2/n) sum (yi - y_hat)",
       b="w0(1) = 0 - 0.05 . (-8) = 0.40. w1(1) = 0 - 0.05 (-13) = 0.65. w(t+1) = w(t) - eta grad L(w(t))",
       c="w0 = 0.40 - 0.05 . 0.40 = -1.6. w1 = 0.65 - 0.05 . 0.65 = -2.6. y_hat = -1.6 + (-2.6) x. residuals "
         "(yi - y_hat_i) = 3 - (-4.2) = -7.2; 5 - (-6.8) = 11.8. RSS = sum (yi - y_hat)^2",
       d="MSE = (1/n) . RSS",
       e="If eta (learning rate) is too large then it diverges. Feature scaling helps because then it's round and "
         "needs less steps (decrease steps)."),
    gd(8520, 8, marks="VVVXV",
       a="w(t+1) = w(t) - eta grad L(w(t)). dL/dw0 = -(2/n) sum (y - y_hat). dL/dw1 = -(2/n) sum (y - y_hat) xi",
       b="dL/dw0 = -(2/2) sum (3 + 5) = -1 . 8 = -8. dL/dw1 = -(2/2) sum (1 . 3 + 2 . 5) = -1 . 13 = -13. "
         "w0 = 0 - 0.05 . (-8) = 0.40. w1 = 0 - 0.05 . (-13) = 0.65",
       c="Residuals: y - y_hat. y_hat = 0.40 + 0.65 . 1 = 1.05, y_hat = 0.40 + 0.65 . 2 = 1.7. 3 - 1.05 = 2.95, "
         "5 - 1.7 = 4.3. w(t+1) = 0.40 - 0.05 . 0.40 = -1.2",
       d="MSE = (1/n) . RSS. RSS: (y - y_hat)^2: 2.95^2, 4.3^2. MSE: 2.95^2/2, 4.3^2/2",
       e="If eta is too large it diverges. If it is small: slow. If not small and not large: oscillates (e.g. 0.8). "
         "Feature scaling can help gradient descent because it helps to do it with much less steps."),
    gd(8521, 1,
       a="dL/dw0 = 1, dL/dw1 = x",
       b="w(t+1) = w(t) - eta dL(w(t)). w0(1) = 0 - 0.05 (1) = -0.05. w1(1) = 0 - 0.05 (1) = -0.05",
       c="y_hat1 = -0.05 + (-0.05) x = -0.05 - 0.05 = -0.1. y_hat2 = -0.05 + (-0.05) 2 = -0.15",
       d="",
       e="If eta is too large then it may not converge. If the eta is too large: does not converge (drawing). No "
         "feature scaling vs with feature scaling (drawing): easier to find the convergence.",
       note="Total written as '1' (same mark next to item 5)."),
    gd(8522, 8, marks="XVVVV",
       a="dL/dw0 = -(2/2)(3 + 5) => -(2/2)(8) => -8. dL/dw1 => -(2/2)((3 . 1) + (5 . 2)) = -(2/2)(13) => -13",
       b="0 - (-8 . 0.05) = +8 x 5/100 = +40/100 = +0.4. 0 - (-13 . 0.05) => +13 x 5/100 => +0.65",
       c="y_hat = w0 + w1 x >> (y_hat = +0.4 + 0.65 x): +0.4 + 0.65 (1) => +1.05; 0.4 + 0.65 (2) => 2.6",
       d="MSE before: sum (yi - y_hat)^2 / n => ((3 - 0)^2 + (5 - 0)^2)/2 => (9 + 25)/2 => 34/2 => 17. After => "
         "((3 - 1.05)^2 + (5 - 2.6)^2)/2 =>",
       e="If eta is too large, the model might diverge and 'jump' the global minimum (since its steps downwards are "
         "too large). Feature scaling ensures the valley isn't narrow and deep but well rounded, which will lead to "
         "fewer and 'smoother' iterations. Hence less steps for the descent."),
    gd(8523, 4, marks="VXXXV",
       a="dL/dw0 = -2 sum (x - x_hat). dL/dw1 = -2 x sum (x - x_hat). MSE = RSS/n, RSS = sum e^2, e = y - y_hat, "
         "y_hat = w0 + w1 x",
       b="w(t+1) = w(t) - eta grad L(w(t)) = (1 - 2 eta) x. (1 - 2 (0.05))(1) = 0.9, (1 - 2 (0.05))(2) = 1.8. "
         "w1(0) = 0, w0(0) = 0: 0 - 0.9 (0) = 0, 0 - 1.8 (0) = 0",
       c="Table x 1, 2; y 3, 5; x - x_bar -0.5, 0.5; y - y_bar -1, 1; prod 0.5, 0.5. x_bar = 1.5, y_bar = 4. "
         "sum (x - x_bar)^2 = 0.5, sum (x - x_bar)(y - y_bar) = 1. w1 = 1/0.5 = 2. w0 = y_bar - w1 x_bar = 4 - (2)(1.5) "
         "= 1. y_hat = 1 + 2x. e = 3 - (1 + 2 (1)) = 0, e = 5 - (1 + 2 (2)) = 0. Residuals = 0, 0. RSS = 0, MSE = "
         "RSS/n = 0/2 = 0",
       d="The gradient descent step doesn't change, meaning it might be slow convergence because the learning rate "
         "is too small.",
       e="If eta is too large it will diverge. Feature scaling can help diverge by scaling features so gradient "
         "descent can effectively converge to the local / global minimum."),
    gd(8524, 4, marks="VXXXV",
       a="x = [1, 2], y = [3, 5]. x_bar = (1 + 2)/2 = 1.5, y_bar = (3 + 5)/2 = 8/2 = 4. dL/dw0 = -(2/n) sum "
         "(yi - y_bar_i)^2 = -(2/2) [(3 - 4)^2 + (5 - 4)^2] = -1 (1 + 1) = -2. dL/dw1 = -(2/n) sum (yi - y_bar_i)^2 "
         "xi = -(2/2) [(3 - 4)^2 (1) + (5 - 4)^2 (2)] = -1 [1 + 2] = -3",
       b="w1 = sum xi yi / sum xi^2 = (2 + 15)/5 = 17/5. w(1) = w(0) - eta grad L = w0 (1 - eta w0) = -2 (1 + 0.1) "
         "= -2. w0 = 0; w0 = 4 - (-2 x 1.5) = 7.75",
       c="y_hat = w0 + w1 x = 3.75 - 2 x 2 = 3.75 - 4. residuals = yi - y_hat_i",
       d="the steps of gradient descent will change after the update because the x will increase the update. "
         "w2 = w1 + (1 - 0.05 w)",
       e="if eta is too large it can divergence and the model can be not converge. overfitting."),
    gd(8525, 2, marks="XXXXV",
       a="",
       b="",
       c="",
       d="MSE before the first update: MSE = 2.5/2 = 1.25. MSE = RSS/n, RSS = residual sum of squares, RSS = 2.5. "
         "W_new = W_current - 0.05 - W_current",
       e="If eta is too large it may optimize faster, but it may skip some best values. So the optimization quality "
         "is not guaranteed to be well. That's why we should select an eta between small and large. We can select "
         "eta by checking the result and then trying with another eta and find the best eta. Feature scaling can "
         "help gradient descent because it makes values easy to compromise, also it prevents overfitting."),
    gd(8526, 4,
       a="dL/dw0 = (1/n) sum (y - y_hat)^2. dL/dw1 = -(1/n) sum (y - y_hat)^2 x. (Also: w1 = sum (x - x_bar)(y - "
         "y_bar) / sum (x - x_bar)^2 = -6, w0 = y_bar - w1 x_bar = 4 - -6 . 1.5 = 13, y_hat = 13 - 6x)",
       b="w0(1) = w0(0) - 0.05 . dL(w0(0)) = 0 - 0.05 . 1 = -0.05. w1(1) = w1(0) - 0.05 . dL(w1(0)) = 0 - 0.05 . 0 = 0",
       c="w0(2) = w0(1) - 0.05 . dL(w0(1)) = -0.05 - 0.05 . 1 = -0.1. w1(2) = w1(1) - 0.05 . dL(w1(1)) = 0 - 0.05 . 0 "
         "= 0. pred: y_hat = -0.1 + 0. residuals: y - y_hat, RSS = sum y - y_hat",
       d="MSE = RSS/n",
       e="If eta is too large, gradient descent may never find the optimal minimum, the descent will not oscillate "
         "between large numbers, since every ... Feature scaling helps because features use the same scale.",
       note="Items 2-4 marked X, item 5 ticked, item 1 unmarked: item marks left out (total only)."),
    gd(8527, 8,
       a="L = (1/n) sum (yi - (w0 + w1 xi))^2 = (1/n)((3 - w0 - w1)^2 + (5 - w0 - 2 w1)^2). dL/dw0 = (-2 (3 - w0 - "
         "w1) - 2 (5 - w0 - 2 w1))/2. dL/dw1 = (-2 (3 - w0 - w1) - 4 (5 - w0 - 2 w1))/2",
       b="L(w0(0), w1(0)) = 1/2 (3^2 + 5^2) = 34/2 = 17. w0(1) = w0(0) - eta . (-2 . 3 - 2 . 5)/2 = -0.05 . (-16/2) "
         "= 0.05 . 8 = 0.40. w1(1) = w1(0) - eta . (-2 . 3 - 4 . 5)/2 = -0.05 . (-26/2) = 0.05 . 13 = 0.65",
       c="y_hat1 = 0.40 + 0.65 . 1 = 1.05, y_hat2 = 0.40 + 0.65 . 2 = 1.70. e1 = y1 - y_hat1 = 3 - 1.05 = 1.95, "
         "e2 = y2 - y_hat2 = 5 - 1.70 = 3.30. w0(2) = w0(1) - eta . (-2 (3 - 0.4 - 0.65) - 2 (5 - 0.4 - 0.65 . 2))/2, "
         "w1(2) = w1(1) - eta . (-2 (3 - 0.4 - 0.65) - 4 (5 - 0.4 - 0.65 . 2))/2",
       d="MSE0 = (3^2 + 5^2)/2 = 17. MSE1 = (1.95^2 + 3.30^2)/2 = . The error decreased. Therefore we got closer to "
         "a local minimum.",
       e="If eta is too large, then one step might overshoot a local minimum in such a way that we end up further "
         "from it; we might find a way (drawing). Feature scaling helps because without it a different eta might be "
         "better for different axes because of scales. But if we rescale everything we might avoid ugly things "
         "such as long, narrow corridors.",
       note="(-1) next to items 3-4; item marks left out (total only)."),
    gd(8528, 4, marks="VXXXV",
       a="MSE error = (1/n) sum (yi - y_hat_i)^2, n = 2, x1 = 1, x2 = 2, y1 = 3, y2 = 5, eta = 0.05. dL/dw0 = "
         "-(2/n) sum (yi - w0 - w1 xi)^2. dL/dw1 = -(2/n) sum (yi - w0 - w1 xi)^2 xi",
       b="y_hat1 = 0 + 0 . 1 = 0, y_hat2 = 0 + 0 . 2 = 0. dL/dw0(0) = -(2/2)((3 - 0)^2 + (5 - 0)^2) = -1 (9 + 25) = "
         "-36. dL/dw1(0) = -(2/2)((3 - 0)^2 + (5 - 0)^2 . 2) = -(9 + 50) = -59. w0(1) = w0(0) - eta dL/dw0 = 0 - 0.05 "
         "(-36) = +1.8. w1(1) = w1(0) - 0.05 (-59) = +2.95",
       c="predictions: y_hat1 = 1.8 + 2.95 . 1 = 4.75, y_hat2 = 1.8 + 2.95 . 2 = 7.7. e1 = 3 - 4.75 = -1.75, "
         "e2 = 5 - 7.7 = -2.7. gradients: dL/dw0(1) = -(2/2)((3 - 4.75)^2 + (5 - 7.7)^2) = -1 (3.0625 + 7.29) = "
         "-10.3525. dL/dw1(1) = -1 ((-1.75)^2 . 1 + (-2.7)^2 . 2) = -17.6425. weight update: w0(2) = 1.8 - 0.05 "
         "(-10.3525) = 2.318. w1(2) = 2.95 - 0.05 (-17.6425) = 3.832",
       d="MSE before first update: MSE = (1/n) sum (yi - y_hat_i)^2 = 1/2 ((3 - 0)^2 + (5 - 0)^2) = 1/2 (9 + 25) = "
         "36/2 = 18. MSE after: 1/2 ((3 - 4.75)^2 + (5 - 7.7)^2) = 1/2 ((1.75)^2 + (-2.7)^2) = 5.176. The MSE decreased "
         "after the first step so the gradient descent stepped into the right direction.",
       e="If eta is too large it diverges and doesn't reach the minimum (eta > 1), or it oscillates but eventually "
         "reaches the minimum (eta = 0.8 for example, 0.5 < eta < 1). Without feature scaling, the loss surface "
         "becomes elongated, because the variables' scales are very different from each other. In this case the GD "
         "number of steps will dramatically increase. That's why it is advised to do feature scaling before GD."),
]
