"""
Text Mining test 2, Part II - Cluster evaluation (7 points). Transcribed from the photos sent on 2026-12-04
(zip 'Test 2 text mining'): IMG_8449 = first half of the question (no student work); IMG_8450 - IMG_8457 = one
student page each with the rest of the question, the full answer and the professor's total (black ink, out of 7).
The '(1)' files in the zip are exact duplicates; IMG_8442 - 8448 in the same zip are gradient-descent pages
already in gd_part2.py. 8 papers, all complete.

Four parts: A(a) silhouette per review, A(b) average + interpretation, B(a) purity, B(b) internal vs external
evaluation -> stored as parts a, b, c, d. No points per part are printed and the professor wrote only the total
(red X marks on a few lines), so the paper total is compared with the grader's total.
Points per part (given by the user, 2026-12-04): A(a) 2, A(b) 1.5, B(a) 1.5, B(b) 2 = 7.
Student names are not stored.
"""

POINTS = {"a": 2, "b": 1.5, "c": 1.5, "d": 2}  # split given by the user (2026-12-04): A(a) 2, A(b) 1.5, B(a) 1.5, B(b) 2

QUESTIONS_CE = {
    "cluster_eval": {
        "exam": "cluster", "lecture": "Text Mining (cluster evaluation)", "max_points": 7, "points": POINTS,
        "text": (
            "Cluster evaluation. An online platform applies a clustering algorithm to group 8 customer reviews into two "
            "clusters. A. Internal evaluation - Silhouette coefficient. For four selected reviews, the average distance "
            "to the other members of the same cluster, a, and the average distance to the nearest other cluster, b, "
            "are: R1 a = 1, b = 4; R2 a = 2, b = 5; R3 a = 3, b = 6; R4 a = 4, b = 8. "
            "(a) Calculate the silhouette coefficient for each review. "
            "(b) Calculate the average silhouette coefficient of the four reviews and briefly interpret the result. "
            "B. External evaluation - Purity. The actual categories of the reviews are known. The distribution of the "
            "categories across the two clusters is: Cluster 1: Technology 4, Health 0; Cluster 2: Technology 1, "
            "Health 3. "
            "(c) Calculate the purity of the clustering. "
            "(d) Explain the difference between internal and external cluster evaluation. What does each measure?"),
        "reference": {
            "a": "s = (b - a) / max(a, b). R1: (4 - 1)/4 = 0.75; R2: (5 - 2)/5 = 0.6; R3: (6 - 3)/6 = 0.5; "
                 "R4: (8 - 4)/8 = 0.5.",
            "b": "Average = (0.75 + 0.6 + 0.5 + 0.5)/4 = 2.35/4 = 0.5875. All values are positive, so each review is "
                 "closer to its own cluster than to the nearest other cluster; about 0.59 means a reasonably good, "
                 "clearly separated clustering, but not perfect (1 would be ideal, 0 = on the border between clusters).",
            "c": "Purity = (sum of the majority class count in each cluster) / N = (4 + 3)/8 = 7/8 = 0.875.",
            "d": "Internal evaluation uses only the data and the cluster assignments, no true labels: it measures "
                 "cluster quality from the geometry, i.e. cohesion (how compact each cluster is) and separation (how "
                 "far clusters are from each other), e.g. the silhouette coefficient. External evaluation compares the "
                 "clusters with known ground-truth labels: it measures how well the clusters agree with the true "
                 "categories, e.g. purity, NMI, ARI.",
        },
    },
}


def ce(img, total, a="", b="", c="", d="", note=""):
    return {"exam": "cluster", "id": f"CE-{img}", "photo": img, "question": "cluster_eval", "professor_score": total,
            "part_scores": None, "parts": {"a": a, "b": b, "c": c, "d": d}, "note": note}


PAPERS_CE = [
    ce(8450, 6,
       a="s = (b - a)/max(a,b). S_R1 = (4 - 1)/max(1,4) = 3/4 = 0.75; S_R2 = (5 - 2)/max(2,5) = 3/5 = 0.6; "
         "S_R3 = (6 - 3)/max(3,6) = 3/6 = 0.5; S_R4 = (8 - 4)/max(4,8) = 4/8 = 0.5",
       b="S_avg = (S_R1 + S_R2 + S_R3 + S_R4)/4 = 0.5875. The average silhouette score shows that the reviews are "
         "closer to their current cluster than to the rest. The groups are well separated.",
       c="Purity = (4 + 3)/(4 + 3 + 1) = 7/8 = 0.875",
       d="The internal evaluations check the geometry of the clusters, they don't use labels. External evaluations "
         "need labels, it measures how well the groups that get created match the ground truth."),
    ce(8451, 7,
       a="Silhouette of R1: (b - a)/max(a,b) = (4 - 1)/4 = 3/4 = 0.75. Silhouette of R2: (5 - 2)/5 = 3/5 = 0.6. "
         "Silhouette of R3: (6 - 3)/6 = 3/6 = 1/2 = 0.5. Silhouette of R4: (8 - 4)/8 = 4/8 = 1/2 = 0.5",
       b="Average S = (0.75 + 0.6 + 0.5 + 0.5)/4 = 0.5875. All scores are more than 0 & closer to 1 which indicates "
         "that the reviews are clustered correctly, even though R3 & R4 are in between correct clustering & 0 which "
         "is on the border. But when averaging, 0.5875 is closer to 1, so we could say that the sorting was okay.",
       c="Purity = sum of majority class / total nb of reviews = (4 + 3)/8 = 7/8 = 0.875",
       d="Purity gives a better result than silhouette (which is internal), & that is because internal metrics focus "
         "more on the geometric distances & shapes while external metrics look at the human labels to reference the "
         "results & evaluate. So external metrics would depend on labels & measure the ability of the algorithm to "
         "match human-labeled topics, while internal metrics rely on geometry & measure the distance."),
    ce(8452, 7,
       a="S_R1 = (b - a)/max(a,b) = (4 - 1)/4 = 0.75; S_R2 = (5 - 2)/5 = 0.6; S_R3 = (6 - 3)/6 = 0.5; "
         "S_R4 = (8 - 4)/8 = 0.5",
       b="S_avg = (0.75 + 0.6 + 0.5 + 0.5)/4 = 0.5875. The documents are organised (assigned) well to the clusters.",
       c="total = 4 + 1 + 3 = 8. Purity = (4 + 3)/8 = 0.875",
       d="Internal evaluation such as silhouette is used for geometry. External cluster evaluation (NMI, ARI, Purity) "
         "are used for agreement."),
    ce(8453, 6,
       a="S = (b - a)/max(a,b). R1 = (4 - 1)/4 = 0.75; R2 = (5 - 2)/5 = 0.6; R3 = (6 - 3)/6 = 0.5; "
         "R4 = (8 - 4)/8 = 0.5",
       b="(0.75 + 0.6 + 0.50 + 0.50)/4 = 0.59. This is +ve and fairly high, so it means cluster is well separated.",
       c="(4 + 3)/8 = 0.875 = 87.5%. The only mismatch is the tech review in cluster 2.",
       d="The internal cluster measure only uses internal data and cluster assignments. External evaluation compares "
         "with the true known labels."),
    ce(8454, 1.5,
       a="Silhouette coefficient for each: R1: |1| - |4| = 3; R2 => |2| - |5| => 3; R3 => |3| - |6| = 3; "
         "R4 => |4| - |8| = 4",
       b="S = (b - a)/(a, b) = ((4 + 5 + 6 + 8) - (1 + 2 + 3 + 4))/4 = (23 - 10)/4 = 13/4 = 3.25. This is a "
         "relatively high score and it means that the clusters are tightly coupled up within the clusters.",
       c="Purity of the clustering: 'This measures how perfect the silhouette score fares.'",
       d="Internal cluster means the distance of each point within the cluster: if you are in a group, what's the "
         "distance between you and the members of your group (cluster). External cluster refers to the distance "
         "between the clusters: if you are in a class that has 3 groups, what's the distance between each group in "
         "the class.",
       note="Parts A, B(a) and B(b) crossed through in red."),
    ce(8455, 4,
       a="(Copied the table as a = 1, 2, 3, 4 and b = 5, 6, 7, 8.) Silhouette: R1 = S1 = (5 - 1)/5 = 1; "
         "R2 = S2 = (6 - 2)/6 = 4/6 = 2/3 = 0.6; R3 = S3 = (7 - 3)/7 = 4/7 = 0.57; R4 = S4 = (8 - 4)/8 = 1/2 = 0.5",
       b="Average (R1 + R2 + R3 + R4) = (1 + 0.6 + 0.5 + 0.57)/4 = 2.67/4 = 3/4 = 0.75. Scale: -1 same, 0 in borders, "
         "1 nearest. 0.75 -> internal evaluation describes it more close to nearest cluster.",
       c="Purity = 7/8 = 0.865",
       d="External -> compares with labels, which are hidden. 3 types -> ARI, NMI, Purity. More focus on meaning of "
         "words. Internal -> Euclidean distance sqrt((x1 - x2)^2 + (y1 - y2)^2); silhouette -> a: close to own "
         "cluster, b: close to other cluster, S = (b - a)/max(b, a), S -> distance of point with clusters; result can "
         "be -1 -> own, 0 -> in border, 1 -> other. The internal, they focus only on distance; they cannot "
         "categorize by the meaning.",
       note="Red X on R1 (correct 0.75), R3 (correct 0.5) and on the average."),
    ce(8456, 5.5,
       a="S = (b - a)/max(a,b) => S(R1) = 3/4 = 0.75; S(R2) = 3/5 = 0.6; S(R3) = 3/6 = 0.5; S(R4) = 4/8 = 0.5",
       b="average sil. = (0.75 + 0.6 + 0.5 + 0.5)/4 = 0.5875. Silhouette score shows that points are categorized in "
         "the right group of clusters, and high value is better, but in our case, it is not that much good result.",
       c="Purity = (4 + 3)/8 = 7/8 = 0.875; formula = (max(cluster 1) + max(cluster 2)) / total docs",
       d="For internal evaluation, we have the clustering we are calculating purity, ARI, silhouette score as a "
         "metric. For external evaluation we have the clusters defined and we are using purity, NMI and ARI as "
         "metrics.",
       note="Red X in the internal-evaluation sentence of B(b)."),
    ce(8457, 6.5,
       a="(b - a)/max(a,b). R1: (4 - 1)/4 = 0.75; R2: (5 - 2)/5 = 0.6; R3: (6 - 3)/6 = 0.5; R4: (8 - 4)/8 = 0.5",
       b="Avg = (R1 + R2 + R3 + R4)/4 = 2.35/4 = 0.5875. The four resulting clusters are almost close to the average "
         "silhouette score, meaning the clusters fit the groups well.",
       c="Purity: total majority of each cluster / total = (4 + 3)/8 = 7/8; clustering purity = 0.875",
       d="Internal clusters evaluates if a cluster fits well within its groups while the external evaluation compares "
         "the resulting clusters with the other clusters.",
       note="Red X on 'compares ... with the other clusters' in B(b)."),
]
