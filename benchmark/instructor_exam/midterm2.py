"""
Midterm 2 (Lecture 3): two open questions, 5 points each, marked by the professor in red.
Transcribed from the 32 photos sent on 2026-11-22 (photos 28, 29, 30 are the same paper -> 30 papers).

Each student answer is graded as a whole (students rarely label (a)/(b)/(c)), on the professor's
0-5 scale. professor_score None = no red mark visible in the photo (to be filled in by the user);
"?" in mark_note = mark visible but hard to read.
"""

QUESTIONS_M2 = {
    "correlation": {
        "exam": "midterm2",
        "lecture": "Lecture 3.pdf",
        "mode": "whole",
        "max_points": 5,
        "text": (
            "Explain the difference between statistical association (correlation) and causality. Why does a strong "
            "correlation between two variables not necessarily imply that one causes the other? In your answer: "
            "(a) define both terms clearly; (b) give a concrete real-world example of a spurious correlation; and "
            "(c) explain the role of external (confounding) variables in misleading interpretations."
        ),
        "reference": {
            "all": "(a) Correlation (statistical association) means two variables vary together: high values of X tend "
                   "to go with high (positive) or low (negative) values of Y; it can be measured, e.g. with Pearson's r. "
                   "Causality means that changing X produces a change in Y. An association can come from X causing Y, "
                   "Y causing X, or an external variable Z causing both, so correlation alone does not prove causality; "
                   "only a randomized experiment can establish it. "
                   "(b) Spurious correlation example: January and June temperatures of cities are strongly correlated, "
                   "but one month cannot cause the other; latitude drives both. Another: ice-cream sales and drownings "
                   "rise together because of hot weather. "
                   "(c) A confounding variable Z influences both X and Y and creates an association between them without "
                   "a causal link; if Z is ignored, one wrongly concludes that X causes Y.",
        },
    },
    "pearson_spearman": {
        "exam": "midterm2",
        "lecture": "Lecture 3.pdf",
        "mode": "whole",
        "max_points": 5,
        "text": (
            "Compare and contrast the Pearson and Spearman correlation coefficients. In your answer address the "
            "following three points: (a) State what type of relationship each coefficient is designed to measure and "
            "give the formula (or definition) of each; (b) State the value range of each coefficient and explain what "
            "the boundary values represent; and (c) Describe a concrete scenario in which Spearman's coefficient would "
            "be more appropriate than Pearson's, and justify your choice."
        ),
        "reference": {
            "all": "(a) Pearson measures the strength and direction of a linear relationship: r = Cov(X,Y) / (sx sy). "
                   "Spearman measures a monotonic (possibly non-linear) relationship: it is the Pearson correlation of "
                   "the ranks, rs = 1 - 6 sum(d^2) / (n(n^2 - 1)). "
                   "(b) Both range from -1 to +1. +1 = perfect positive linear (Pearson) or perfectly increasing monotonic "
                   "(Spearman) relationship; -1 = perfect negative / perfectly decreasing; 0 = no linear (Pearson) or no "
                   "monotonic (Spearman) relationship, which does not mean the variables are independent. "
                   "(c) Spearman is better when the relationship is monotonic but not linear (e.g. y = x^3 or exponential "
                   "growth), when the data are ranks or ordinal (e.g. IQ rank vs hours of TV), or when there are outliers, "
                   "because ranks limit their influence.",
        },
    },
}


# Paper totals out of 10 (Q11 + Q12) given by the user on 2026-11-22 for papers without readable red marks,
# keyed by photo number (photo 17 confirmed as 10). The professor's rule: no red marks = full marks (10/10),
# so photos 13, 14 and 19 are 10 (photo 19 was first written as '1').
PAPER_TOTALS = {2: 6, 10: 10, 12: 3, 13: 10, 14: 10, 15: 5, 16: 2, 17: 10, 18: 10, 19: 10, 22: 6, 26: 6, 27: 8, 31: 8}


def m2(number, photo, q11, q12, s11, s12, note11="", note12=""):
    """One paper -> two records (Q11 correlation, Q12 Pearson/Spearman)."""
    total = PAPER_TOTALS.get(photo, s11 + s12 if s11 is not None and s12 is not None else None)
    # Professor (2026-11-23): Q11 and Q12 are 5 points each, so a paper total of 10 means 5 on both.
    if total == 10 and s11 is None and s12 is None:
        s11, s12 = 5, 5
    base = {"exam": "midterm2", "photo": photo, "paper": f"M2-{number:02d}", "paper_total": total}
    return [
        {**base, "id": f"M2-{number:02d}-Q11", "question": "correlation", "professor_score": s11,
         "parts": {"all": q11}, "note": note11},
        {**base, "id": f"M2-{number:02d}-Q12", "question": "pearson_spearman", "professor_score": s12,
         "parts": {"all": q12}, "note": note12},
    ]


PAPERS_M2 = [
    *m2(1, 1,
        "Two things can be correlated but also not be the cause of each other. Correlation means whenever one variable "
        "changes (increases/decreases) the other one changes too. But in this case we can't simply say that X causes Y, "
        "because there could be a 3rd variable we are not taking into account. For example, in summer months / hot weather "
        "more people are outside. These are correlated, but increasing the amount of people won't cause the weather to go "
        "up. So one doesn't cause the other.",
        "Unlike Pearson, Spearman works with ranks, not the real value. This is useful when working with datasets where "
        "feature variables are too different. In Pearson we get between -1 and 1. It doesn't have to have a unit. Close to "
        "0 means that we didn't deduct anything. So in Spearman it changes between 0 and 1 -> 0 means no correlation where "
        "1 means strong correlation.",
        4, 3, note11="Mark 4 given by the user (no red mark visible next to Q11).",
        note12="Red mark on the photo read as 3 (user first said 2, then asked to use the photo)."),
    *m2(2, 2,
        "Correlation is the relationship between 2 variables. If they tend to get higher or one goes up the other down the "
        "correlation is more positive or negative; if it's close to 0 there is no linear relation between them. a) Strong "
        "correlation does not imply that one causes the other because both can be caused by a third (unknown) reason. "
        "Strong correlation measures whether there is a strong linear connection between 2 variables. b) For example "
        "number of hours studying usually correlates with the performance. c) External variables can lead to misleading "
        "interpretations because they cause that we assume that there is correlation between 2 variables but there is "
        "actually none.",
        "a) Pearson: sum((x - mean x)(y - mean y)) / (sx sy), only linear correlation. Spearman: non-linear correlation but "
        "only for monotonic, for ex. y = x^3; it uses the difference of ranks in each variable. b) It scales between [-1,1] "
        "because of dividing with sx sy, therefore Pearson is unit-free; -1 is negative strong relation, 1 is positive "
        "strong relation, 0 means there's no linear relation. c) We need a non-linear but monotonic scenario, for example "
        "the number of hours watching TV and the exam result. We can rank each variable then calculate with Spearman "
        "because there's no guarantee that there is a linear correlation between them.",
        None, None, note11="No red marks on this page.", note12="No red marks on this page."),
    *m2(3, 3,
        "a) Correlation - statistical association, speaking of two variables X and Y: correlation tells about the "
        "relationship between X and Y. Correlation r is in the [-1,1] range, where -1 describes a negative relationship, "
        "1 a positive relationship and 0 no correlation. Causality tells us whether there is a causal relationship "
        "between X and Y, meaning do X's values lead to or to some extent affect Y's values or not (and also the other way "
        "around, Y -> X); there could also be external variables (such as Z) which could have an effect on these variables. "
        "b) A real-world spurious/strong correlation: strong positive correlation: level of education of a person <-> "
        "yearly income of the same person; strong negative correlation: higher level of self-consciousness in a person's "
        "diet <-> obesity rate / fat-bodyweight ratio. c) For example we had the January-July weather case, where we tried "
        "to interpret the correlation between the two. The diagram with July weather and January weather as axes showed a "
        "potential correlation, whereas there was definitely no causal connection, since both were affected by an external "
        "variable Z, which was latitude in our case.",
        "a) Pearson and Spearman correlation coefficients are designed to measure monotonic and linear/non-linear types of "
        "relationships. Both are used to drop problems related to the variables' different units and thus comparability. "
        "Pearson r = Cov(X,Y) / (sx sy) => adjusted Pearson sqrt(N(N-1))/(N-1) Cov/(sx sy). Spearman r^2 = Cov(X,Y)^2 / "
        "(sx^2 sy^2). b) Pearson has a value range of [-1,1], thus the coefficient makes the correlation's value more "
        "interpretable, and Spearman has a value range of [0,1], which further clarifies the relationship between the two "
        "variables (e.g. r^2 = 0.36 means 36% of Y can be deduced from X). c) For instance, we are trying to find whether "
        "there is a relationship between different items' weight on a marketplace and their prices. Since items differ in "
        "units (dkg, lb, t), Pearson or Spearman could prove useful. Since for example Pearson r = -0.76 wouldn't "
        "necessarily provide useful information regarding the relationship, with Spearman we could further clarify whether "
        "there is a correlation between the two variables or not.",
        5, 3),
    *m2(4, 4,
        "a) Correlation: two events happen at the same time, but they do not cause each other. Causation: link between "
        "events; one is responsible for another happening. b) Number of people drowning on a hot summer day, and ice cream "
        "sales. They are strongly correlated. c) In the previous example we could draw the conclusion that ice cream causes "
        "people to drown, when in fact there is an external value, temperature, which is linked to both ice cream sales "
        "and drowning.",
        "a) Pearson is designed to find linear monotonous correlation. Spearman can find non-linear correlations; the "
        "requirement is to be monotonous. b) Pearson range is [-1;1], where 1 is full positive correlation and -1 full "
        "negative correlation. Pearson is calculated based on covariance, while Spearman is calculated based on ranks of "
        "order. c) Most effective criteria are not linear. If we are mapping kilometres travelled a day to income: poor and "
        "very rich people drive a lot, while the middle class mostly uses public transport. Pearson would fail to catch "
        "this because it's not linear, while Spearman would work because it's monotonous.",
        3, 3),
    *m2(5, 5,
        "Strong correlation between 2 variables doesn't always mean that one causes the other. Sometimes there is a hidden "
        "third variable Z that causes this. For example, on a beach, if the number of people who get sunburned grows, as "
        "well as the number of sold ice creams, it doesn't mean that one caused the other. It probably means that a third "
        "variable, in this case the hot weather, caused it.",
        "The Pearson correlation calculates correlation in a range from -1 to 1. -1 means the 2 variables are correlated but "
        "move in reverse. 0 means that the movement of a variable doesn't justify the movement of another at all. 1 means "
        "that they are perfectly correlated and moving in the same direction. The Spearman is for rank correlation "
        "calculations.",
        4, 2, note11="Red '4' with a '2' and a check under it; 4 assumed, could be 2."),
    *m2(6, 6,
        "a) Correlation: it means that two features of examples have high covariances, so if one decreases or increases we "
        "can see that the other does the same. Causality: if an event implies another; if 'A' happens it means 'B' will "
        "also happen. b) Yesterday a lot of people ate ice cream and a lot of people got sunburn. It happens every time: "
        "when people eat ice cream a lot of people get sunburn. c) In the example clearly people don't get sunburns from "
        "ice cream but because the weather is sunny.",
        "a) Pearson: we measure simply how much the variances of features go together by examples. Spearman: we sort the "
        "examples by a feature and see how much the other feature's sorting goes along with that. b) Spearman can identify "
        "non-linear correlation. c) Correlation of sunlight and the amount of rain [sketch]: they go side by side but their "
        "diagram is not linear.",
        4, 3, note11="Red mark on the photo read as 4 (user first said 3, then asked to use the photo).",
        note12="Mark 3 given by the user (no red mark visible)."),
    *m2(7, 7,
        "If X and Y are correlating, that means they have an impact on each other, not just moving together. Because "
        "causality means there can be another variable Z that can affect X and Y too (external, confounding variable). "
        "Example: in city A the summers are colder than in city B, and in city A the winters are colder too than in city B. "
        "That doesn't mean the warmer summer brings a warmer winter. The solution is Z: the external (confounding) "
        "variable here is the exact place on Earth of the cities.",
        "Pearson (r): [-1;1] are the boundaries. -1 means there is a negative linear relation, 1 means there is a "
        "(positive) linear relation, 0 means there is no linear relation; the limit of the Pearson coefficient is that it "
        "only refers to linear relations. r^2: the square of the Pearson coefficient, [0;1] are the boundaries. Example: the "
        "spread of a virus (for example Covid-19): because the relation here is exponential, not linear, Spearman's "
        "coefficient is more efficient than Pearson's. Spearman (rs): Spearman's coefficient is usable when the relation "
        "is not linear but monotone.",
        4, 3),
    *m2(8, 8,
        "Statistical association -> correlation vs causality. a) Strong correlation between two variables does not "
        "necessarily imply that one causes the other, because there might be another variable (Z) that can influence the "
        "correlation between X and Y. b) For example, we are measuring the correlation between house price and its size "
        "(m2). In this case the location of the house might be a variable that can cause the correlation. c) the role of "
        "external variables",
        "a) what type of relationship each coef is designed to measure. b) the value range of each coef: Pearson: between "
        "-1 and 1, Spearman: between 0 and 1. c) Spearman's coefficient would be more appropriate than Pearson's.",
        4, 2),
    *m2(9, 9,
        "Correlation is how much a variable A changes if variable B is different; this doesn't necessarily prove that one "
        "causes the other (causality). For example, if there are a lot of cars in a city, this causes air quality to be low "
        "and there will also be more accidents. In this case air quality and the number of accidents will have a strong "
        "negative correlation, but no causality. So correlation can be affected by an external variable, if this variable "
        "affects both.",
        "a) Pearson correlation measures linear relationships, while Spearman measures monotone, but not necessarily linear "
        "relationships. Pearson correlation: Cov(X,Y) / (sx sy), where Cov(X,Y) is the covariance of X, Y and sx, sy are "
        "the standard deviations. Spearman uses the same formula on the ranks of the values instead. b) The range is "
        "[-1,1] for both, where -1 means complete negative and 1 complete positive correlation. c) In house pricing smaller "
        "houses are usually more expensive per m2, so their relationship (price and area) isn't linear => Spearman is a "
        "better choice.",
        4, 3, note12="Red mark looks like a 3 written over another digit."),
    *m2(10, 10,
        "a) Correlation is the relationship between 2 features. If feature X goes up or down, feature Y will go up/down "
        "according to X. Causality is the final conclusion. But it does not necessarily imply that one causes the other "
        "because there can be some hidden variables changing the causality. b) For example, when the weather is hot people "
        "buy more ice cream. But we can't say drowning rates are increasing because people buy more ice cream; this isn't "
        "causality. The external (hidden) variable here can be the summer season: people need to refresh, so it can cause "
        "the increase of drownings.",
        "a) Pearson is used because it's invariant of scale and units. Spearman is the version of Pearson but here we use "
        "ranks in the calculation. Pearson is useful in linear relationships. Spearman is useful in both linear and "
        "non-linear, but it has to be a monotonic relationship. b) Spearman's value range: [-1,1]. c) Let's say we have a "
        "dataset with features age and income. Some instances can have lower age but higher income compared to an older "
        "person's income. This is not linear because someone who is 20 years old can have millions of income, but someone "
        "45 years old can have a much lower income. Here we use Spearman and its rank.",
        None, None, note11="No red marks visible.", note12="No red marks visible."),
    *m2(11, 11,
        "a) Correlation: if X and Y are features of a data and the value of X determines the value of Y, we say that there "
        "is a correlation between X and Y. Causality: X and Y (two features of a data) have no correlation between each "
        "other. b) when a data set of people has features of level of education and the amount of income. c) sometimes two "
        "features are not correlated to each other but both of them are correlated to an external variable.",
        "a) Pearson: measures linear relationship. Spearman: measures non-linear relationship in the monotonic case. "
        "b) Pearson: +1: high correlation, 0: no correlation, -1: high negative correlation.",
        2, 1, note11="Mark 2 given by the user."),
    *m2(12, 12,
        "Correlation between two variables means how much one's change affects the other. Even if two variables have a "
        "strong (or weak) correlation, it does not mean there is causality between them. For example January and June "
        "temperature might have a strong correlation, but one does not cause the other; latitude might have an effect (in "
        "this example latitude is the external variable). To say there is causality, you need more background info (which "
        "you don't always have). Causality: if A happens it causes B to happen. Correlation: A explains x% of B's feature.",
        "Pearson correlation's range is [-1;1] while Spearman's is [0;1]. In Pearson's, -1 means there is full negative, "
        "while +1 means full positive correlation. In Spearman's, 0 means no correlation and 1 means strong correlation. "
        "Spearman's ranked coefficients are better if there are outliers in the data. The idea behind Spearman's is to "
        "order the variable, give them a rank and measure the correlation based on these ranks.",
        None, None, note11="No red marks visible.", note12="No red marks visible."),
    *m2(13, 13,
        "a) Causality means when something happens with X then, because of this, something must happen with Y. "
        "Correlation is when something happens with X and this happens also with Y, but the cause can be an external "
        "variable as well as X and Y. b) [blank] c) We can think that there is a causality between the variables when it "
        "isn't in fact.",
        "a) Pearson measures the linear relationship but Spearman can measure the relationship even if it is exponential. "
        "b) Pearson range is between -1 and 1 [-1,1]. Spearman [-1,1]. c) When the relationship is not linear, because "
        "Pearson can't measure it.",
        None, None, note11="No red marks visible.", note12="No red marks visible."),
    *m2(14, 14,
        "a) Correlation: if Cor(X,Y) = 0 no relationship between them, Cor(X,Y) > 0 they are similar, Cor(X,Y) < 0 they "
        "are opposite; it shows the relationship between 2 variables (for example X, Y). Causality: shows if they are not "
        "similar / no relationship. b) [blank] c) If there are samples outside the external variables, they could be "
        "misleading and we have to treat them.",
        "a) Pearson: for linear and monotonic data sets. Spearman: for non-linear data sets. b) Pearson between -1 and 1. "
        "Spearman: between [crossed out]. c) Spearman would be better for weather showing (weather report); it is better "
        "for multiple dimensions, while Pearson is more for max. 2 or 3 dimensions.",
        None, None, note11="No red marks visible.", note12="No red marks visible."),
    *m2(15, 15,
        "a) Correlation can be defined as an association between values: if one increases, does the other one increase or "
        "decrease as well or not. If X increases and Y increases under the same circumstances, X and Y have a positive "
        "correlation; if one decreases while the other increases, they have a negative correlation. Correlation is simply "
        "a measure of association between variables. It doesn't mean that one is causing another; it only means they are "
        "following related patterns. Causality is when one causes another, when variables are dependent on each other. "
        "b) As mentioned in the slides, temperatures of January and June are correlated: as the months approach the end "
        "dates, the temperature tends to increase in both months. c) It can be confused from the correlation of "
        "temperature in Jan and June that they have a causality as well. Using an external variable, latitude, can show "
        "that temperature and latitude have a causality and clear the misinterpretations.",
        "a) Pearson is defined for linear monotonic correlations, e.g. a straight line, however Spearman is for non-linear "
        "monotonic correlations like curves. Pearson gives -1 <= r <= 1 and the sign shows the direction of correlation, "
        "whereas Spearman is r^2. Pearson r = Cov(X,Y) / (sx sy). b) Pearson: -1 <= r <= 1; max positive correlation is at "
        "r = 1 and max negative at r = -1. Spearman r^2 = (Cov(X,Y)/(sx sy))^2, 0 < r^2 <= 1: 0 shows no correlation and 1 "
        "shows totally related (max correlation). c) For any non-linear relations, like height and weight correlation.",
        None, None, note11="No red marks visible.", note12="No red marks visible."),
    *m2(16, 16,
        "Correlation: the two variables are similar. Causality: one variable affects the other. Example: a data set about "
        "the weight of women and men; the weight of women does not affect the weights of men, but for example the "
        "temperature of June affects the temperature of January. The variables are X, Y.",
        "Pearson correlation coefficient: it can define if there is a linear relationship between the variables. Spearman "
        "correlation coefficient: it can define if there are non-linear monotonic relationships. The boundary value of "
        "Pearson is r and of Spearman is r^2; r is always between [0,1].",
        None, None, note11="No red marks visible.", note12="Red strike in Q12 but no mark visible."),
    *m2(17, 17,
        "(a) Correlation means two variables change together, but a strong correlation doesn't prove causality. (b) For "
        "example the temperature of October and November: October's temperature doesn't necessarily cause November's to "
        "decrease. (c) An external variable can affect both of the variables. For example the time of sunshine may affect "
        "the temperature in October and November; it is an observational correlation.",
        "(a) Spearman shows the same direction or trend because it is decided by the ranks of the variables: r = "
        "corr(rank(x), rank(y)). Pearson shows the measure of linear correlation: r = Cov(X,Y) / (sx sy). (b) Both range "
        "from [-1,1]; no correlation = 0 and perfect = 1. (c) For example the relationship between TV shows and IQ: after "
        "ranking, Spearman could show there's no correlation between them, but using Pearson it could show a linear "
        "correlation.",
        None, None, note11="No red marks visible.", note12="Red strike in Q12 (b) but no mark visible."),
    *m2(18, 18,
        "Correlation means that two variables possess the same trend; they move in similar trends. An example is X: the "
        "trend of buying ice cream increases and Y: the trend of people going swimming increases as well. For these two "
        "variables there is a correlation but it does not imply that there is a causality (buying ice cream does not cause "
        "people to go swimming). In other terms, a similar trend or correlation does not mean that one variable is "
        "affecting or causing the other. Here we can explain the role of an external variable in misleading "
        "interpretation, which in my example can be Z: summer. It is an external variable that causes people to buy more "
        "ice cream and to swim more, so it confuses us into thinking that there is a relation between X and Y.",
        "Pearson and Spearman are two correlation coefficients. Pearson works where we have a linear correlation; "
        "Spearman works when we have a non-linear correlation, but only with trends that only go up or down (not multiple "
        "variations). Pearson is measured from the covariance of the data and ranges from -1 to 1: r = 0 non-linear "
        "correlation, r = 1 positive linear correlation, r = -1 negative linear correlation. Spearman works with the ranks "
        "of the data and is measured using r^2, which is between 0 and 1. Example for Pearson: the prices of houses are "
        "linearly correlated with the surface. Spearman we use in situations where X affects Y in a positive or negative "
        "trend but not linearly at every point.",
        None, None, note11="No red marks visible.", note12="No red marks visible."),
    *m2(19, 19,
        "a) Statistical association (correlation) = when it can be observed that when A changes, B also changes -> there "
        "is some correlation between A and B. Causality = a lot stronger, means that A causes B to change, i.e. A has an "
        "effect on B. If A-B is causality => A-B is association; the other way is not a true implication! b) As in the "
        "lecture, we saw that there is a correlation between temperature in January and June: cold winter correlates with "
        "warm summer (only for continental climate data). However this is not causality; there can be another variable "
        "like latitude that influences both Temp Jan and Temp June. c) In the example of b), latitude/longitude can be "
        "external variables that influence the correlation a lot and can lead to misleading interpretation of the data.",
        "a) Pearson: r = Cov(x,y) / (sx sy). Spearman: compute the ranks of the variables and then estimate using the "
        "ranked covariance; ranks get added to the formula. b) Pearson: [-1;1], describes how strong the linear "
        "correlation between 2 variables is; -1 = strong negative, 0 = no correlation, 1 = strong positive. Spearman "
        "describes how strong the correlation is for monotonic function data; [-1;1]; -1 = strong negative, 0 = no "
        "correlation, 1 = strong positive. c) Spearman is stronger than Pearson because it can compute correlation also for "
        "monotonic functions that might not be linear, like an x^3 function. Here Pearson would fail/mislead, but Spearman "
        "would be good.",
        None, None, note11="No red marks on this page ('Total: 9' at the edge belongs to another paper).",
        note12="No red marks on this page."),
    *m2(20, 20,
        "Statistical association: when features have similarity in the dataset. But these similarities do not necessarily "
        "mean that some features always depend on another, i.e. causality. One example would be cities with latitudes and "
        "temperatures, as there are external factors like the season of the year that impact the result.",
        "Pearson works best with functions of type y = ax + b; for others Spearman is better, as long as it's monotonic of "
        "course.",
        2, 1),
    *m2(21, 21,
        "a) With correlation we want to know the relationship between two variables. Causality: X can cause Y and Y can "
        "cause X, but their strong relationship doesn't mean one is caused by the other. b) For example the strong "
        "correlation between the length and the diameter when we talk about abalones. c) External variables can be "
        "misleading if they are not correlating well with the other two variables.",
        "a) Pearson describes a linear relationship between two variables; Spearman is designed to measure a non-linear "
        "relationship. b) Sk = 0 means symmetric distribution, Sk > 0 means positive distribution, Sk < 0 means negative "
        "distribution. c) Spearman's coefficient would be more appropriate for a non-linear but monotonic scenario.",
        2, 0),
    *m2(22, 22,
        "a) Correlation indicates how a change in a variable reflects on another variable, negatively or positively. On the "
        "other hand, causality refers to a deeper relation, like reason -> consequence. So every causality is a "
        "correlation but not every correlation is a causality. b) Example: the number of ice cream sales and sunglasses "
        "sales can create a correlation. c) But none of them causes the other. The external variable can be temperature: "
        "since the temperature increases gradually in summer, both products' demand spikes.",
        "Pearson and Spearman correlation coefficients are two distinct types that indicate the relation between two "
        "variables. Range: both of them [-1,1]; -1 -> strong negative, 1 -> strong positive, 0 -> almost independent. "
        "Pearson aims to measure linear relationships, so it is used for numerical data such as weight, size etc. "
        "Spearman, on the other hand, is designed to find non-linear ones. Example: two variables, absences and final "
        "grade: absence can influence the final grade directly by points, and the one who doesn't attend is more likely "
        "to obtain fewer points. [Sketches: a line labelled 'Pearson more efficient', a decreasing curve labelled "
        "'Spearman more efficient'.]",
        None, None, note11="No red marks visible.", note12="No red marks visible."),
    *m2(23, 23,
        "a) Correlation shows the relationship between the chosen variables, while causality represents independency "
        "between variables. If the correlation is greater than 0 (k > 0) there is a positive correlation; if it is less "
        "than 0 (k < 0) there is a negative correlation. b) For example, let's assume a worker's data is given. Variables "
        "are 'work hours' and 'salary'. The more hours the worker works, the more salary the worker gets. There is a "
        "positive correlation. c) Example: ice-cream sales during summer time. When it's 25 C sales are 40; when it's 35 C "
        "sales are 50. Question: what will the sales be when it's 45 C? Answer: sales might not increase, because at this "
        "absurdly high temperature no one would go out to buy ice cream.",
        "The Pearson correlation coefficient is quite good with measurement units of the variables and its range is "
        "[-1,1]. If there is a non-linear monotonic relationship between variables, the Pearson correlation coefficient "
        "can detect it. The Spearman correlation coefficient is used for the cases of linear relationships between "
        "variables.",
        4, 3),
    *m2(24, 24,
        "Correlation, if strong, often means that two variables have an association. So X implies Y = Y implies X. But not "
        "necessarily, because it may be a non-linear association between the two. Causality: if X causes Y to change, then "
        "Y causes X to change. Maybe both can change because of a third variable Z. c) External variable: if two variables "
        "are not correlating well enough, the interpretations can be misleading.",
        "a) Pearson: linear correlation; Spearman: non-linear, but monotonic. Sk = 0 symmetric, Sk > 0 right skewed (high "
        "values towards mean), Sk < 0 left skewed (low values toward mean). c) Spearman is better in a non-linear but "
        "monotonic association.",
        2, 2, note12="Red mark hard to read (looks like 'q' with a check); 2 assumed, could be 4."),
    *m2(25, 25,
        "a) Correlation is when two features' values move in a similar way, but there is no concrete proof one is causing "
        "the other. Causality: the two values are dependent and measuring one can predict the outcome of the other. "
        "b) Like bird sizes and bird egg sizes: we can use one value to predict the other. External variables can ... "
        "[unfinished]",
        "Pearson correlation is good for measuring monotonic linear correlations and trends, but when the two values do "
        "not rise or fall linearly, like x^2, y^3, Spearman is better. It not only measures their ... in multiple "
        "dimensions -> correlation matrix. Pearson range [-1,1]. Spearman range [-1,1].",
        3, 3),
    *m2(26, 26,
        "a) Correlation is a normalized covariance (the data is normalized, so the measures are more efficient). "
        "Correlation is when two variables can influence each other; measuring their correlation is a way to see how strong "
        "the influence can be. Correlation does not necessarily imply causality. b) An example of a spurious correlation is "
        "between the variables 'age' and 'knowledge': a higher age does not necessarily imply higher knowledge but it makes "
        "it very likely. c) External (confounding) variables are variables that can influence multiple other variables the "
        "same way. For example the temperature increases for both June and July, but it is most likely caused by an "
        "external variable like latitude, and they do not correlate with each other.",
        "a) Pearson and Spearman both measure how strong the correlation between two variables is. Spearman is calculated "
        "with ranks; Pearson is calculated using min and max. b) The value range for both is [-1,1]. Close to -1 means a "
        "strong negative correlation, close to +1 a strong positive one, close to 0 means no (linear) correlation. "
        "c) Spearman is more efficient for non-linear data, which has to be monotonous. It is more appropriate because it "
        "uses ranks.",
        None, None, note11="A red '1 1/2' (circled) at the right edge near Q11 (c); unclear which question it belongs to.",
        note12="No clear red mark."),
    *m2(27, 27,
        "(a) Correlation: X follows Y's changes; they change together. Causality: X causes Y, directly. (b) Y = 2X + b: Y "
        "follows X when it increases, but X can't cause Y. Such as weather change and different patients from two "
        "hospitals. (c) External variables influence the correlation a lot: for example, in weather observations, if an "
        "external weather change is special and we take it as normal, it will lead to misleading interpretations.",
        "(a) Pearson correlation coefficients capture the linear relationship between two variables: Cov(X,Y) / (sx sy). "
        "Spearman correlation coefficients capture the non-linear monotonic relationship between two variables: Cov(X,Y) / "
        "(sx sy). (b) Pearson r in [-1,1]: when it is -1, negative linear relationship, Y decreases as X increases; when it "
        "is 0, X and Y don't have a linear relationship; when it is 1, positive linear relationship. Spearman r^2 in [-1,1]: "
        "-1 negative monotonic non-linear relationship; 0 no monotonic relationship; 1 positive non-linear monotonic "
        "relationship. (c) Spearman's coefficient can fit a large range because it is useful for non-linear relationships, "
        "but it takes a long time to compute.",
        None, None, note11="No red marks visible.", note12="No red marks visible."),
    *m2(28, 28,
        "Correlation means a linear or non-linear association between variables, meaning changes are related in both "
        "(increase, decrease). Causality means one event is the reason for another to occur. For example taxi fare is "
        "strongly correlated with time spent on the road, but we can't say one causes the other.",
        "Pearson = Cov(X,Y) / (SD(X) SD(Y)). Spearman = rank of the Pearson correlation. Pearson measures linear relation. "
        "Value [-1,1]: -1 means one increases and the other decreases, so negative linear; 1 means positive linear; 0 means "
        "statistically independent.",
        3, 3, note11="Photos 28, 29 and 30 are the same paper.", note12="Photos 28, 29 and 30 are the same paper."),
    *m2(29, 31,
        "a) Correlation is when we can determine a relationship between variables by mathematical calculations: we can find "
        "out whether a variable's value has an impact on another variable's value, and if so to what extent. Causality is "
        "when it is certain that a variable's value has an impact on the other variable's value. b) If we analyze the "
        "temperatures in January and June in the same year and find that when the temperature was higher in January it "
        "was also higher in June, it does not necessarily mean that the temperature in January has an effect on the "
        "temperature in June. c) Based on the example in b), the correlation between two values (X, Y), temperatures in "
        "January and June, might be influenced by an external variable (Z), the humidity. So it's important not to jump "
        "to conclusions when determining correlation. Correlation does not necessarily imply causality.",
        "a, b) Pearson correlation is best used when trying to measure the relationship of linear data, while Spearman "
        "correlation can be used for non-linear, monotonic data; the Pearson method fails on non-linear data. Both "
        "coefficients range between -1 and 1 (both ends included). If the coefficient is -1, the 2 variables change value "
        "in opposite directions (if x becomes greater, y becomes smaller); if it is 1, they change in the same direction. "
        "c) Spearman's coefficient would be more appropriate than Pearson's when the data has an outlier. Spearman's method "
        "ranks the values and determines the correlation based on those ranks, so for the values 1, 2, 3, 100 the ranks "
        "would be 1, 2, 3, 4 => the outlier does not ruin the method.",
        None, None, note11="No red marks visible.", note12="No red marks visible."),
    *m2(30, 32,
        "a) Correlation means that the shapes of the two distributions are similar, and their relationship: k > 0 positive "
        "correlation, k < 0 negative correlation. Causality means that one of the variables directly influences the other "
        "one. b) A: 'number of ice creams sold during the summer'; B: 'number of heatstrokes during summer'. c) In this "
        "case, instead of eating more ice cream causing more heatstrokes, there is an external variable, 'average "
        "temperature during summer', which is the cause of both. A confounding variable is often the cause of both of the "
        "related variables.",
        "Pearson is often basic to understand, as it can only be used for less linear. Range from [-1 to 1]: -1 is inverse "
        "correlation, +1 is positive correlation. Spearman coefficient is useful in more linear relations compared to "
        "Pearson.",
        4, 2),
]
