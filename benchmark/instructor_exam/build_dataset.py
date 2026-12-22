"""
Instructor-scored exam set (professor recommendation E): real student answers to two
course exam questions (Lecture 5: DBSCAN and K-Means), graded by the professor out of 10.

Transcribed from the 31 photos sent on 2026-11-21 (photo 4 = duplicate of photo 2, not kept).
Text is transcribed as written (spelling lightly normalised); "[unreadable]" marks words that
could not be read, "" marks a part with no answer. Scores of photos 19 and 22 confirmed by the user.
2026-12-03: P08, P19, P21 (parts missing from the photo) and P26 (text did not match the clearer
photo) were removed; P32-P35 from a second set of photos replace them. P22 corrected from 10 to 7.

Writes:
  questions.json  - the two questions and their reference answers
  answers.jsonl   - one line per student paper (30 for midterm 1)

Run from the project root:  python benchmark/instructor_exam/build_dataset.py
"""

import json
import sys
from pathlib import Path

OUT = Path(__file__).resolve().parent

QUESTIONS = {
    "dbscan": {
        "lecture": "Lecture 5.pdf",
        "text": (
            "Consider the following one-dimensional dataset A=1, B=2, C=3, D=4, E=7, F=12, G=13 to be "
            "clustered with DBSCAN using the L2 distance, Eps = 1.5 and MinPts = 2. "
            "(a) Define core, border and noise points, and briefly describe how DBSCAN builds a cluster starting from a core point. "
            "(b) Classify every point as core, border or noise, and give the resulting clusters. "
            "(c) DBSCAN is sensitive to its parameters Eps and MinPts. Explain why this is a problem (e.g. what happens if Eps is "
            "much too large or much too small). State one further limitation of DBSCAN. "
            "(d) Unlike K-Means, DBSCAN does not require the number of clusters as input. Explain why, and explain why it can find "
            "clusters of arbitrary shape. "
            "(e) Suppose an outlier with value 100 is added to the dataset. Explain, without computing, how DBSCAN would treat this "
            "point and compare with what K-Means would do. "
            "(f) Suppose the data contain one very dense cluster and one very sparse cluster. Explain why a single value of Eps may "
            "fail, and name an algorithm that handles this situation better."
        ),
        # Official solution from the professor (2026-12-03): MinPts INCLUDES the point itself.
        # Graded as run "v2"; the first reference (below, "reference_v1") is kept for the record.
        "reference": {
            "a": "Core point: has at least MinPts points (including itself) within its Eps-neighborhood. Border point: has fewer "
                 "than MinPts points in its Eps-neighborhood but lies within the Eps-neighborhood of a core point. Noise point: is "
                 "neither a core nor a border point. DBSCAN starts from a core point and expands its cluster by adding "
                 "density-reachable points; neighboring core points expand the cluster further.",
            "b": "MinPts includes the point itself. Number of points in each Eps-neighborhood: A 2, B 3, C 3, D 2, E 1, F 2, G 2. "
                 "Core: A, B, C, D, F, G. Noise: E. There are no border points. Cluster 1: {A, B, C, D}; Cluster 2: {F, G}; "
                 "Noise: {E}.",
            "c": "DBSCAN depends heavily on Eps and MinPts. If Eps is too small, many points become noise or clusters become "
                 "fragmented. If Eps is too large, separate clusters may merge into one large cluster. Another limitation: DBSCAN "
                 "struggles with clusters having significantly different densities.",
            "d": "DBSCAN discovers the number of clusters automatically from the density structure of the data; K does not need "
                 "to be specified. It connects neighboring core points and their density-reachable points. Unlike K-Means, it does "
                 "not rely on distances to centroids or spherical cluster assumptions, so it can identify arbitrarily shaped "
                 "clusters, such as rings, elongated structures or irregular groups.",
            "e": "DBSCAN: the point at 100 has no sufficiently dense neighborhood, so it is classified as noise and the existing "
                 "clusters remain unchanged. K-Means: the point must be assigned to one of the clusters; its extreme value pulls "
                 "the corresponding centroid towards 100, which may distort the cluster center and change other assignments.",
            "f": "DBSCAN uses a single global Eps value. If Eps is small enough for the dense cluster, points in the sparse cluster "
                 "may become noise; if Eps is increased for the sparse cluster, the dense cluster may connect to other points or "
                 "separate clusters may merge. OPTICS or HDBSCAN are suitable alternatives because they better identify clusters "
                 "with varying densities.",
        },
        "reference_v1": {
            "a": "A core point has at least MinPts neighbours within radius Eps (the point itself is not counted). A border point has "
                 "fewer than MinPts neighbours but lies within Eps of a core point. A noise point is neither. DBSCAN starts from an "
                 "unvisited core point, adds all its Eps-neighbours to the cluster, and keeps expanding from every core point it adds "
                 "(chain reaction); border points join the cluster but do not expand it.",
            "b": "Neighbours within 1.5: A{B}, B{A,C}, C{B,D}, D{C}, E{}, F{G}, G{F}. Core: B, C. Border: A, D. Noise: E, F, G. "
                 "One cluster {A, B, C, D}.",
            "c": "If Eps is too small most points become noise and real clusters break apart; if it is too large separate clusters "
                 "and noise merge into one cluster (the same holds for MinPts). Further limitation: it struggles with clusters of "
                 "varying density (also high cost, O(n^2) without an index, and hard to parameterise).",
            "d": "Clusters emerge from connected dense regions, so their number is not fixed in advance. Because clusters grow by "
                 "chaining Eps-neighbourhoods, they can follow any shape, whereas K-Means assigns points to the nearest centroid "
                 "and therefore favours spherical clusters.",
            "e": "DBSCAN: 100 has no neighbour within Eps, so it is labelled noise and the clusters do not change. K-Means must put "
                 "it in a cluster: it pulls a centroid towards itself (here it would end up alone in one cluster with all other "
                 "points in the other), distorting the partition.",
            "f": "A dense cluster needs a small Eps and a sparse one a large Eps: one value either breaks the sparse cluster into "
                 "noise or merges the dense region with other points. OPTICS (or HDBSCAN) handles varying densities better.",
        },
        "note": "reference_v1 assumed a point does not count itself in MinPts (guessed from a 10/10 paper); the professor's "
                "official solution counts it, so 'reference' was replaced by the official solution (run v2).",
    },
    "kmeans": {
        "lecture": "Lecture 5.pdf",
        "text": (
            "Consider the following one-dimensional dataset X = {1, 2, 3, 8, 9, 10} to be clustered with K-Means (K = 2) using "
            "the L2 distance. Initial centers are mu1 = 1 and mu2 = 4. "
            "(a) Briefly describe the steps of the K-Means algorithm, including its stopping criterion. "
            "(b) Run the algorithm until convergence. For each iteration, give the cluster assignment of every point and the "
            "updated centers. "
            "(c) K-Means is sensitive to the initialization of its centers. Explain why this is a problem and describe one way to "
            "reduce it. State one further limitation of K-Means. "
            "(d) Which objective K-Means minimizes, why it always converges, and why it may stop at a local rather than the best "
            "solution. "
            "(e) How an outlier at 100 would affect the centers and the partition, with no computing needed. "
            "(f) How to choose K when it isn't known."
        ),
        "reference": {
            "a": "Choose K initial centers; assign every point to its nearest center (L2); recompute each center as the mean of its "
                 "points; repeat until the assignments (or centers) no longer change or a maximum number of iterations is reached.",
            "b": "Iteration 1 (centers 1, 4): {1,2} and {3,8,9,10}; new centers 1.5 and 7.5. Iteration 2: {1,2,3} and {8,9,10}; "
                 "new centers 2 and 9. Iteration 3: same assignment, centers unchanged: stop.",
            "c": "Different initial centers can lead to different final partitions (local minima), so results are not reliable. "
                 "Reduce it by running several random initialisations and keeping the lowest within-cluster sum of squares, or by "
                 "k-means++. Further limitation: K must be chosen in advance; it assumes spherical, similar-size clusters; it is "
                 "sensitive to outliers.",
            "d": "It minimises the within-cluster sum of squared distances to the centers (WCSS). Neither the assignment step nor "
                 "the update step can increase it and there are finitely many partitions, so it converges. It is a greedy descent, "
                 "so it stops at the local minimum reached from its initialisation; finding the global optimum is NP-hard.",
            "e": "The outlier pulls the center of its cluster far towards 100; with K = 2 it would likely form a cluster on its own "
                 "{100} while all other points share one cluster, destroying the natural two-group partition.",
            "f": "Run K-Means for several K and compare: elbow method on WCSS, silhouette, Davies-Bouldin or Calinski-Harabasz "
                 "index, stability; also use domain knowledge.",
        },
    },
}


def paper(photo, question, score, a="", b="", c="", d="", e="", f="", note=""):
    return {"id": f"P{photo:02d}", "photo": photo, "question": question, "professor_score": score,
            "parts": {"a": a, "b": b, "c": c, "d": d, "e": e, "f": f}, "note": note}


PAPERS = [
    # ---------------------------- DBSCAN ----------------------------
    paper(1, "dbscan", 5,
          a="Core pt: a point that has more than or equal to MinPts and in its Eps-neighborhood. Border pt: a point that has "
            "less than MinPts within radius Eps and lies within Eps neighborhood of any core pt. Noise pt: a point that has less "
            "than MinPts within radius Eps and doesn't lie within Eps neighborhood of any core pt.",
          b="",
          c="Eps is used to specify the radius of the neighborhood of a given pt used to determine point density. MinPts: minimum "
            "points of a given cluster. If Eps is too big the neighborhood becomes too large meaning distinct clusters and noise "
            "get merged into one large cluster. A limitation for DBSCAN is that it can't handle data with varying densities and sizes.",
          d="DBSCAN is a density-based algo that can't handle spherical/elliptical shapes, therefore it operates best on arbitrary "
            "non-convex shapes.",
          e="",
          f="One very dense cluster and one very sparse cluster can cause a value of Eps to fail because DBSCAN can't handle data "
            "with varying densities, however OPTICS can.",
          note="(b) crossed out; (f) written in the margin."),
    paper(2, "dbscan", 9,
          a="DBSCAN chooses a point and if that point within the Eps (radius) has MinPts or more neighbours then that's a core "
            "point. If it's within the Eps of a core point but doesn't have enough neighbours then that's a border point. And if it "
            "is neither then that's a noise point. Once we find the first core point we search for others and add the core and "
            "border points to the cluster. Noise points are not added and border points can't bring other points with itself.",
          b="Starting point B=2 (2-1.5=0.5, 2+1.5=3.5): C is added, A is added too. B is a core point now, then C=3 (3+1.5=4.5): D "
            "is added (border point). D=4 (4+1.5=5.5, 5.5<7): E not added. Starting point now E=7 (7+1.5=8.5<12), not part of any "
            "cluster (noise point). F and G also noise points because MinPts is 2.",
          c="When Eps is too small we won't be able to obtain all the points that might be needed, because we won't have enough "
            "neighbor points, therefore cluster building will stop quickly. On the other hand if Eps is too large we will end up "
            "adding some potential noise points too and get a bad cluster. Same logic with MinPts. Another limitation is "
            "complexity: O(N^2).",
          d="Because DBSCAN has Eps and MinPts. With the help of these it can identify the core, border and noise points that make "
            "up the cluster and helps to differentiate one cluster from the other. K-Means uses vector quantization, that's why it "
            "can't find clusters of arbitrary shape.",
          e="DBSCAN would see that outlier as a noise point and won't add it to the cluster. K-Means would assign it to the closest mu.",
          f="If there's too much difference between the sparsity of clusters when we choose a single value for Eps (let's say a "
            "large number) then we will end up adding the points of a very dense cluster to the sparse cluster and see it as one. "
            "Way better algorithm would be OPTICS for this.",
          note="Photo 4 is the same paper."),
    paper(3, "dbscan", 8,
          a="Classifies the points and if it's dense enough inside the Eps it'll be considered a cluster around the core points. A "
            "core point has equal or more neighbours than the MinPts within the Eps radius neighbourhood. A border point has less "
            "neighbours than the MinPts within the Eps radius but is in the Eps neighbourhood of a core point. A noise point has "
            "less neighbours than the MinPts in the Eps neighbourhood and is outside of a core point.",
          b="A: border, B: core, C: core, D: border, E, F, G: noise. (A,B,C) (B,C,D) are clusters.",
          c="Eps is the radius of the neighbourhood. If it's too large smaller clusters can be joined into huge ones, while if it's "
            "too small then small clusters appear with lots of noise points. MinPts stands for the density within the Eps, the min. "
            "needed points/neighbours to be classified dense enough (core points). It is hard to parameterize, high computational "
            "cost (O(n^2)), not good with varying densities.",
          d="K-means searches for exact number of clusters and is biased towards spherical clusters. It is also sensitive to noise. "
            "DBSCAN does not have these, therefore it can detect different shapes of clusters.",
          e="DBSCAN would simply treat it as a noise point, because it's not sensitive to outliers/noise, while K-means is sensitive "
            "to it: it would keep on going to try to put it into a cluster.",
          f="If the Eps would be small there would be loads of small clusters within the dense area, while the sparse cluster would "
            "have loads of noise points. The high Eps would classify the dense cluster as one and the sparse another one. HCA would "
            "do a better job.",
          note="Score written as 9 then corrected to 8."),
    paper(7, "dbscan", 7,
          a="Core points: has more than MinPts neighbors within Eps radius, including itself. Border points: has fewer than MinPts "
            "neighbors within Eps, but it lies within the Eps neighborhood of any core point. Noise: a point has fewer than MinPts "
            "neighbors within radius Eps and does not lie within the Eps neighborhood of any core point. It chooses a point, defines "
            "the area with radius, counts if it is more than MinPts: yes, assign it as core; not, then moves further.",
          b="F, G both core. E always noise. (Sketches label A, B, C, D as core.)",
          c="If we choose Eps too large then it will search for neighbors in larger area radius. This can result in fail because in "
            "this large area different clusters may be included which need to be separated. Limitations: high complexity O(N^2), "
            "difficult to parameterize.",
          d="",
          e="",
          f="OPTICS handles it better than DBSCAN. As DBSCAN works based on densities, in sparse dataset it may fail as some values "
            "of Eps may not be enough for finding neighbors and form clusters.",
          note="Counts the point itself in MinPts (differs from the professor's convention)."),
    paper(24, "dbscan", 8,
          a="A core point is a data point that has at least MinPts amount of data points in its neighborhood, defined by Eps. A "
            "border point is a data point that lies within the Eps radius of a core point, but itself isn't a core point. A noise "
            "point is not a core point AND is not in the Eps radius of a core point either. A cluster is a collection of data points "
            "in a core point's radius.",
          b="I will assume the core point itself doesn't count towards the MinPts value. That way: A: border, B: core, C: core, "
            "D: border, E: noise, F: noise, G: noise. Cluster 1: A, B, C. Cluster 2: B, C, D.",
          c="If Eps is too small, the meaningful clusters cannot be created, as the algorithm won't detect the points belonging to "
            "similar clusters; if it's too large, there will be too many clusters, no differentiation between data, which destroys "
            "the purpose of clustering. DBSCAN can also struggle when the densities of clusters vary greatly.",
          d="DBSCAN uses distance measures such as L2 which are unaffected by the 'shape' of data. The number of final clusters also "
            "isn't needed, since the algorithm will find the right clusters, given the right parameters.",
          e="DBSCAN would identify it as an outlier and mark it as a noise point, while K-Means would eventually take a mean with "
            "the 100, creating an unrepresentative representative.",
          f="A single value of Eps may fail because whatever value clusters well in a dense area will miss connections in the sparse "
            "one. K-Means handles this situation better."),
    paper(25, "dbscan", 9,
          a="A core point is a point that has more than MinPts neighbors within radius Eps. Border point: a point that has fewer "
            "than MinPts neighbors within radius Eps, and it lies within the Eps-neighborhood of any core point. Noise point: a point "
            "that has fewer than MinPts neighbors within radius Eps but does not lie within the Eps-neighborhood of any core point. "
            "DBSCAN starts with defining the core points and then adds all the points that are in its neighborhood into one cluster "
            "and then moves on (ignores outliers and noise).",
          b="A: border, B: core, C: core, D: border, E: noise, F: noise, G: noise. The clusters: C1 = {A, B, C, D}.",
          c="DBSCAN is sensitive to its parameters because MinPts and the radius Eps define the nature of the point (outlier, core "
            "or border), so if Eps is too large many points which are outliers will be considered as border or core points, and "
            "vice versa. One further limitation: complexity, high computational cost, the hardness to define the correct parameters.",
          d="DBSCAN does not need the number of clusters in advance because it discovers the clusters based on the density and "
            "sparse data, unlike K-means that computes the distance with the centroids that must be defined.",
          e="DBSCAN will treat this point as an outlier and it will not affect the clusters, unlike K-means that measures the "
            "distance of this outlier compared to a centroid, so it will affect the clusters.",
          f="A single value of Eps will fail because the small dense cluster needs a small Eps to define the points exactly and "
            "correctly, and the big density needs a bigger Eps because if it's small some points will be noise. The algorithm that "
            "handles this situation better is OPTICS.",
          note="Professor marked (e) wrong."),
    paper(27, "dbscan", 5,
          a="Core point: a point is a core point if it has more data in its neighboring radius than the other point. Border point: "
            "a point has fewer points in its radius Eps than MinPts, but lies within a core point. Noise point: a point has fewer "
            "points in its radius Eps than MinPts and does not lie within the Eps-neighborhood of a core point. Creating high density "
            "spaces that are separated by low density areas.",
          b="",
          c="If Eps is too large, then it can merge together the clusters. If Eps is too small, then it can treat it as a noise "
            "point. Difficult to parametrize, high computational cost, high complexity.",
          d="DBSCAN does not presume the cluster shape or their numbers, detects outliers, creating high density spaces that are "
            "separated by low density areas.",
          e="K-means: 1. K initialization 2. connect every x to its center mu 3. if it cannot change then STOP 4. rerun (gravity "
            "center). DBSCAN would treat it as an outlier.",
          f="It cannot handle it very well if Eps is too large or small. I would say prototype-based and distribution-based "
            "algorithms handle this situation better."),
    paper(28, "dbscan", 8,
          a="A core point lies exactly at the MinPts, while the border point doesn't reach the MinPts but is within the Eps "
            "neighborhood. If it doesn't satisfy both criteria, then it is a noise point. DBSCAN builds a cluster from the core point "
            "by computing the similarities in terms of the distance used, and the thresholds that have been set.",
          b="Core = 2, Border = 1, 3, 4, Noise = 7, 12, 13. Cluster (B), cluster (A, C, D) and cluster (E, F, G).",
          c="If Eps is much too large then some noise points might become a border point; if it is too small then there might not "
            "be substantial structure. DBSCAN tends to also struggle with varying densities.",
          d="It doesn't require the number of clusters as input because it's a density-based algorithm that's less sensitive to "
            "noise/outliers, and can identify irregularly shaped clusters. Having no ground-truth labels allows it to find clusters "
            "of arbitrary shape.",
          e="DBSCAN would treat this as a noise point and it will appear at a larger distance of dissimilarity, while K-means would "
            "have a problem as the initialization of the clusters affects the results.",
          f="A single value of Eps may fail because there's already an evident distance of its dissimilarities; it works best on "
            "really dense regions. An HCA would handle this situation better as it considers the distance to the best nearest "
            "cluster, and provides a dendrogram for better partitioning."),
    paper(29, "dbscan", 3,
          a="Core point: a point has the MinPts in center within radius Eps. Border points: a point has the MinPts neighbors within "
            "radius Eps. Noise points: a point has fewer than MinPts within radius Eps and does not lie within any core point. "
            "Search until only one cluster is left: assign it.",
          b="(Only a sketch of circles labelled noise point, border and core point.)",
          c="Sensitive to noise and outliers.",
          d="Because it doesn't have to explain numbers or shapes of clusters.",
          e="DBSCAN is sensitive to outliers, so we can't do that with DBSCAN.",
          f="OPTICS is better than DBSCAN.",
          note="Score corrected to 3."),
    paper(30, "dbscan", 10,
          a="Core: at least as many points as MinPts within the eps radius. Border: fewer points than MinPts but within the range "
            "of a core point. Noise: fewer points than MinPts and not within range of a core point. It starts from a core point and "
            "adds every point in the eps range; a core point is added if within range, like a chain reaction.",
          b="Core: B, C. Border: A, D. Noise: E, F, G. Clusters: one cluster with ABCD.",
          c="If the eps radius is too big, we might merge together clusters that are not supposed to be merged, because we make the "
            "criterion looser. Similarly we might make the data too separated or broken up if we lower the eps radius. Same goes for "
            "MinPts. Another limitation of DBSCAN is that it has trouble with varying densities.",
          d="We don't need to define k, because it calculates distance between points and not between a point and a centroid, so "
            "we don't need to define initial comparison points. K-means uses a centroid point which marks the center of a future "
            "cluster and uses euclidean distance to compute the cluster, which makes it favor spherical shapes. DBSCAN works in the "
            "way explained above, so it is not sensitive to shape.",
          e="DBSCAN would compute its properties and classify it (core/border/noise), whereas K-means would force it into one of "
            "the clusters (DBSCAN would detect it as outlier and K-means would add it).",
          f="OPTICS would handle it better. A single value might fail because it does not take into account that there are "
            "different densities, so it might break up the less dense cluster for example (see my answer for c)."),
    paper(31, "dbscan", 8,
          a="Core point: it has more than MinPts points in its Eps-neighborhood. Border point: it has less than MinPts data points "
            "in its Eps-neighborhood but it lies within an Eps-neighborhood of a core point. Noise: it has less than MinPts "
            "neighbors in its Eps-neighborhood and does not lie within an Eps-neighborhood of any core point. DBSCAN finds a core "
            "point and collects all neighbors in its Eps-neighborhood. Investigate its neighbors: let xn be a neighbor of the core "
            "point, collect the neighbors of xn; if xn has more than MinPts neighbors, its neighbors are added to the points to "
            "investigate. Add all xn to the cluster if xn has no cluster yet.",
          b="A: core, B: core, C: core, D: core, E: border, F: noise, G: noise. (Pairwise distances listed in the margin.)",
          c="If Eps is too small the clusters will contain less data and if Eps is too large it can happen that all points are in "
            "the same cluster. The same for MinPts: if it is too small every point can be a core point and if it's too large every "
            "point will be labeled as noise. Further limitation: high complexity.",
          d="DBSCAN only uses the distance between the points and a minimum number of points. If eps is too large there may be "
            "only 1 cluster and if it's too small no clusters will be found. So the number of clusters only depends on the density "
            "of the data, and the shape won't matter.",
          e="It will be a noise point with DBSCAN, and K-Means won't find the outlier.",
          f="If there is variety in density one Eps won't be good to find all clusters. OPTICS."),
    # ---------------------------- K-Means ----------------------------
    paper(5, "kmeans", 5,
          a="Initialize the k centers, then assign each x to the closest center. If no update of the clusters it will stop. Else "
            "mu_i is the gravity center of the cluster.",
          b="mu1 = {1,2,3}, mu2 = {8,9,10}.",
          c="K-Means is sensitive to the initialization of its centers, and it's a problem because there may be a situation where we "
            "don't know the number of centers. To reduce it we can run the algorithm several times to get the centers or best center "
            "parameter. K-Means limit is it can only capture spherical or almost spherical shapes; a non-convex shape will be missed.",
          d="Converges to a local minimum. It may stop at a local rather than best because it can trap in an infinite loop.",
          e="K-Means is sensitive to outliers. It would affect the centers via worse clustering.",
          f="You can choose K by running the algorithm several times and choosing the best. Or you can use another algorithm to "
            "initialize the centers.",
          note="Professor marked (d) and (e) wrong and wrote 'How??' next to (f)."),
    paper(6, "kmeans", 10,
          a="1. Initialize K random points (mu of the K clusters). 2. Assign each point to the closest mu point. 3. If the partition "
            "doesn't change: STOP. 4. Recalculate the mu points so that each one is the gravitational center (mean) of its cluster. "
            "5. Go to 2.",
          b="Init K=2, mu1=1, mu2=4. K1: 1,2; K2: 3,8,9,10. Changed. New mu1 = (1+2)/2 = 1.5, mu2 = (3+8+9+10)/4 = 7.5. K1: 1,2,3; "
            "K2: 8,9,10; changed. New mu1 = 2, mu2 = 9. K1: 1,2,3; K2: 8,9,10; didn't change: STOP.",
          c="Different initial centers may result in vastly different clusters and therefore give very different results to the "
            "same problem. Solution: run the algorithm many times. Limitation: K-means cannot handle non-convex shapes and/or "
            "different density areas; prone to noise and outliers.",
          d="K-means is proven to monotonically decrease the sum of squared distances after each step, J(t+1) <= J(t). Therefore it "
            "is guaranteed to find a local minimum, and it is unable to climb out of a local minimum 'pit'. Finding the global "
            "minimum is NP-hard.",
          e="An outlier of 100 would heavily bias its cluster's mean toward itself, meaning that at the next step many datapoints "
            "would be considered to be in another cluster. In the end only the 100 would be in cluster K2 and all the others in K1.",
          f="Run K-Means many times with different values for K and decide K based on an internal index that corresponds to the best "
            "partition, like the silhouette score or DB score. Another option is to get the opinion of an expert's domain knowledge."),
    paper(9, "kmeans", 10,
          a="1. Initialize K centres. 2. Assign each observation to its closest center. 3. Recalculate the positions of the centers "
            "based on the mean of their assigned points. 4. Repeat steps 2-3 until the assignments stop changing or the convergence "
            "tolerance is reached.",
          b="Iteration 1: C1 = 1,2; C2 = 3,8,9,10; new centers mu1 = 1.5, mu2 = 7.5. Then C1: 1,2,3; C2: 8,9,10; mu1 = 2, mu2 = 9. "
            "Then C1: 1,2,3; C2: 8,9,10.",
          c="It is a problem because the final clusters produced might depend on the initial positions of the centers; this can be "
            "reduced by using many different random initializations. Another limitation is it can't handle non-convex/curved shapes "
            "well, and you need to define K.",
          d="It minimizes the squared dispersion between the points and their centroids. It converges because the centers are "
            "recomputed as the mean of their assigned points, so it either decreases or stays the same but can't increase. It can "
            "stop at a local min but not the global min because it stops converging, but that is still not the global best solution.",
          e="It would massively increase the center mu2, and we would have two clusters, one with 1,2,3,8,9,10 and one with 100; it "
            "will also increase mu1.",
          f="Running the algorithm many times with different numbers of centers or using another clustering algorithm to decide."),
    paper(10, "kmeans", 5,
          a="The 2 center points are randomly selected. Each data point then gets assigned to its closest cluster. After each "
            "assignment, the center point is recalculated based on the points that are already in that cluster. The iteration stops "
            "when the clusters (and center points) don't change anymore.",
          b="Iteration 1: cluster1 = {1}, cluster2 = {3}; centers 1 and 3. Iteration 2: {1,2}, {3,8}; centers 1.5 and 5.5. "
            "Iteration 3: {1,2}, {3,8,9}; centers 1.5 and 20/3. Iteration 4: {1,2}, {3,8,9,10}; centers 1.5 and 30/4.",
          c="If the center points get initialized close to each other, they can split a cluster that should be 1 cluster into 2 "
            "different ones, and the algorithm may miss another cluster and include it with another cluster. To solve this we run "
            "the K-Means algorithm several times to take luck out of the equation. Another limitation is that it cannot detect "
            "outliers or noise.",
          d="Finding the best solution is an NP-hard problem; we cannot solve it with today's technology. K-Means minimizes the "
            "computation time (O(n)).",
          e="It would change the value of the center point drastically. One cluster would be dense while the other one won't be dense.",
          f="We have to look at the data and visualize it if we can. It is also favorable to ask a domain expert.",
          note="Score corrected to 5; professor marked (b), (d), (f) wrong and (e) with '?'."),
    paper(11, "kmeans", 10,
          a="Starting from a given number of points mu_n(0), in each step we assign each point to the closest mu_n value (according "
            "to the chosen metric, L2 here), then we calculate the center of each cluster (mu_n(k) after the k-th step), and we "
            "repeat until the clusters don't change.",
          b="Assignments C(1): 1 1 2 2 2 2 with centers 1, 4; C(2): 1 1 1 2 2 2 with centers 3/2, 15/2; C(3): 1 1 1 2 2 2 with "
            "centers 2, 9. So C1 = {1,2,3}, C2 = {8,9,10}.",
          c="(2D sketch) In this example the two clusters should obviously be the points on the left vs the points on the right, but "
            "with these initial means the clusters will be the lower points vs the upper points. One fix is to run the algorithm "
            "several times with random starting points.",
          d="Objective: sum over i of min over k of ||x_i - mu_k||. At each step this value cannot increase (it is monotonically "
            "decreasing), meaning once a local minimum is reached it cannot move on from it. With a finite number of data points "
            "there is a finite number of possible partitions for a given K, so at each step either at least one point changes "
            "cluster or we stop.",
          e="It would greatly affect the center of its cluster, until it would create a cluster of its own (gradually moving the "
            "center towards itself).",
          f="Try different numbers and see what works (evaluate using clustering metrics). It might also be a good idea to "
            "initialize the centers as the output of another clustering method, maybe one where the number of clusters is not a "
            "parameter."),
    paper(12, "kmeans", 5,
          a="First we choose a K value and run the algorithm step by step. When the K-Means algorithm reaches the minimum it will "
            "stop, but there is a second step where we can restart it over again.",
          b="K=2, mu1=1, mu2=4 (not completed).",
          c="K-Means being sensitive to the initialization is a problem because it can't detect the outliers; a small difference "
            "could change the results. To reduce this problem we can run the algorithm again; we need to represent the cluster shapes.",
          d="It stops when it reaches the min. location; that means this is the best minimum but still in the radius.",
          e="It can create more distance and run the algorithm; it can move the centers.",
          f="",
          note="Score corrected to 5; professor marked (d) and (f) wrong."),
    paper(13, "kmeans", 10,
          a="First we pick the initial centers, then: 1. Assign every point to the closest center. 2. Move the center to the "
            "gravitational center of the cluster. 3. If the centers don't move, STOP. 4. Go to 1.",
          b="1st iteration: C1 = {1,2}, C2 = {3,8,9,10}, mu1 = 1.5, mu2 = 7.5. 2nd iteration: C1 = {1,2,3}, C2 = {8,9,10}, "
            "mu1 = 2, mu2 = 9. 3rd iteration: same clusters, mu1 = 2, mu2 = 9. STOP.",
          c="The initialization is a problem because different initial centers will give different clusters. We can reduce this by "
            "running the algorithm multiple times. Other limitations include the need to define K ahead of time and bias toward "
            "spherical clusters.",
          d="K-Means minimizes the squared euclidean distance. It always converges because both the assigning and the recentering "
            "step can only lower it. This is also the reason it stops at a local minimum, since it would have to step towards a "
            "worse solution first.",
          e="The outlier pulls the centers toward it, which in this case would result in a cluster with only 100 and another with "
            "the rest of the numbers.",
          f="We can choose K by trying multiple values and evaluating them with an external or internal index. We can also plot the "
            "index against K and choose visually. We can choose based on stability. It is also wise to choose based on our "
            "understanding of the domain, our goal and the opinion of an expert."),
    paper(14, "kmeans", 10,
          a="0. Initialize k centroid points. 1. Classify each point into the cluster whose centroid it is closest to. "
            "2. Re-calculate centroids, then go to 1. Stop when no centroid moves meaningfully (at least a pre-determined distance "
            "threshold) or the algorithm has reached a pre-determined maximum iteration count.",
          b="Setup: mu1 = 1, mu2 = 4; clusters C1 = {1,2}, C2 = {3,8,9,10}. Iteration 1: mu1 = 1.5, mu2 = 7.5; clusters C1 = {1,2,3}, "
            "C2 = {8,9,10}. Iteration 2: mu1 = 2, mu2 = 9; same clusters. K-means stops here, as the centroids will no longer move.",
          c="Without prior knowledge of the data, center initialization is hard, and an incorrect choice might cause very different "
            "(and wrong) results. One solution: run the algorithm multiple times with randomly initialised centers. One further "
            "limitation: incapable of identifying non-spherical clusters such as two concentric rings.",
          d="Average distance from the centroid each datapoint is assigned to. It converges because this is >= 0 and monotonically "
            "decreases in each iteration. It might stop at a local minimum if centers are wrongly initialised; the algorithm is then "
            "incapable of opting to increase this distance.",
          e="It would pull mu2 up to a very high number such that each datapoint other than 100 would be closer to mu1 and be "
            "assigned to C1; in only a few iterations 100 would be its own cluster while the rest settle in C1.",
          f="Use multiple values and assess which yields the best clustering; or, if possible, try to visualise the data; or use a "
            "different clustering method and see how many clusters it produces."),
    paper(15, "kmeans", 8.5,
          a="Initialise K clusters, assign each point to its closest center, update each center to the mean of its assigned points, "
            "repeat until the centers remain unchanged.",
          b="{1,2} to mu1, {3,8,9,10} to mu2; mu1 = 1.5 ~ 2, mu2 = (3+8+9+10)/4 = 30/4 = 7.5 ~ 8.",
          c="K-Means is sensitive because different starting points can lead to weirdly different local minima and clusters.",
          d="K-Means minimizes the within-cluster sum of squares (WCSS) as objective; it is not trying to increase it, and the best "
            "solution does not always define the final output, so it rather stops at a local minimum.",
          e="An outlier at 100 can pull its assigned cluster's center farther than it should be. Manipulative.",
          f="",
          note="Per-part marks visible in red; (f) not visible in the photo."),
    paper(16, "kmeans", 5,
          a="Start with initialization of K, initialise the centers, compute the distance between each data point and the centers, "
            "put every point in the closest cluster, then repeat until there is no change.",
          b="Initialize K. Initialize the centers for each cluster. Compute the distance with euclidean distance; assign the point to "
            "the closest cluster. Repeat until there is no change (tol).",
          c="K-means is sensitive to the initialization because it is chosen randomly, so it is not verified that it is the best "
            "choice. To reduce it we have to change K until we see the best results and points are in the same center. One "
            "limitation: you have to fix K from the start.",
          d="K-means may stop at a local rather than the best solution because when there is no change and each point is in a "
            "cluster it will stop, even if it is not the best solution. K-means may be faster.",
          e="An outlier at 100 will affect the centers; there will be a difference between the clusters, a big gap in the distance.",
          f="We choose K with a random value.",
          note="(b) gives the steps but does not run the algorithm; professor marked (f) wrong."),
    paper(17, "kmeans", 6,
          a="(1) Pre-specify the number of clusters K and the initial centers, the shape of the clusters (generally spherical), "
            "pre-set max iteration and min_rad. (2) Compute the distance between the points and centers. (3) If the removal distance "
            "is smaller than min-radius, or the iteration reaches the maximum iteration, then stop. (4) Else, repeat step (2) and "
            "recompute the centers (update). Stopping criterion is step (3).",
          b="One iteration: {1}, {2,3,8,9,10}; two iteration: {1,2}, {3,8,9,10}; mu1 = 1.5, mu2 = 7.5; C1 = {1,2,3}, C2 = {8,9,10}.",
          c="Because K-Means depends on the initialization of its centers to compute the distance with other points. The elbow rule "
            "is a good way to reduce it. Limitations: sensitive to noise points and outliers; need to pre-specify the number of "
            "clusters and shape; performs poorly for non-spherical clusters.",
          d="Radius is minimized, because the removal distance is smaller than it, which leads to convergence. It may stop at a local "
            "minimum because the centers are initial and we don't know the ground-truth points; it is a hard problem.",
          e="C1 = {1,2,3,8,9,10}, C2 = {100}. The outlier will be seen in a group.",
          f="We can compute the mean of the points, or just randomly choose K. Divide them into an average number.",
          note="Per-part marks: a 0, b 3, c 1.5, d 0, e 1, f 0."),
    paper(18, "kmeans", 10,
          a="Pick k random points as centers; check the distance of every other point to mu1 and mu2; a point closer to mu1 is added "
            "to the mu1 cluster and vice versa. After every point is added to a cluster, take the mean of both clusters and make "
            "them the new centers; repeat until the centers (and hence the clusters) stop changing. Find the variance in each "
            "cluster, reinitialise the centers 2-3 more times, compare variances and choose the clusters with least variance.",
          b="(Distance table.) 1st iteration: (1,2) (3,8,9,10), means 1.5 and 30/4. 2nd iteration: (1,2,3) (8,9,10), means 6/3 = 2 "
            "and 27/3 = 9. 3rd iteration: C1 = (1,2,3), C2 = (8,9,10). We stop here.",
          c="If we initialize 2 points both from one cluster, the variance in the cluster will increase; if centers are close to "
            "each other, they will not cluster correctly. We can solve it by reinitialising the centers a few times. Another issue "
            "is it can't cluster non-convex data very nicely; it struggles with non-spherical clusters.",
          d="K-means aims to minimize the variance in a cluster; it finds a locally best solution as it's restricted by the centers: "
            "choosing a centre, and then finding the best centre.",
          e="An outlier at 100 will skew the data and increase the mean; because we only use the mean to find the centre, the centre "
            "will be skewed towards 100 and won't represent the correct centre. Precisely, all the values will enter one cluster and "
            "100 will form another cluster: {1,2,3,8,9,10} and {100}.",
          f="Trial and error: test different values of k and choose the one that gives the best quality clusters."),
    paper(20, "kmeans", 10,
          a="1. Randomly, or after another algorithm, place the K initial centers. 2. Calculate the closest centroid for each "
            "observation. 3. Group the observations into K groups based on the closest center. 4. Calculate the arithmetic mean of "
            "the K groups; these are the new centers. 5. If the centers didn't move, or on average moved less than a threshold, "
            "stop. 6. Go to (2).",
          b="Iteration 1: assignment 1 1 2 2 2 2, new centers 1.5, 7.5. Iteration 2: assignment 1 1 1 2 2 2, new centers 2, 9. "
            "Iteration 3: 1 1 1 2 2 2, centers 2, 9: new centers are the same, convergence, stop.",
          c="It is a problem because it determines where K-means converges: at every iteration it decreases the average squared "
            "distance, but it converges to a local optimum. A common way to combat this is to run the algorithm several times with "
            "random/different initialisations and keep the best result (n_init in sklearn). K-means can only identify spherical or "
            "almost spherical clusters, and has a hard time with clusters of different sizes and densities.",
          d="It minimizes the average sum of squared distances, monotonically: the center is always computed to be the closest on "
            "average to its group's observations, so the sum of squared errors decreases and it converges. The center cannot "
            "'escape' its group majority, which is also why it may stop at a local optimum: it is a greedy algorithm, so if the "
            "center (a ball) starts in the wrong place it goes down and gets stuck at a local optimum.",
          e="Outliers distort centers and lower the quality of the partition. Here 100 would make mu2 = 26 after the first "
            "iteration, and from the 2nd iteration on we would have a cluster of 1 and a cluster of 6 observations.",
          f="There are algorithms that help find K; ask an expert of the field; choose an internal index (CH or DB index), evaluate "
            "different Ks, plot it and look for the optimum or use the elbow method; test stability via resampling or slightly "
            "changing other (non-K) parameters."),
    paper(22, "kmeans", 7,
          a="It starts with K (2) clusters (centers). In each step it merges the closest point to each center (measured with L2), "
            "and recalculates the center, until it reaches a maximum limit of iterations or hits the convergence limit.",
          b="Clusters {1}; {4}: closest to 1 is 2, to 4 is 3, so clusters {1,2}, {3,4}; recalculating the center: clusters {1,2}, "
            "{3,4,8}; then {1,2}, {3,4,8,9}; then {1,2}, {3,4,8,9,10}.",
          c="Depending on the initialization the clusters can be really different and inaccurate. To combat this the algorithm "
            "should be executed multiple times with different initial centers. Another limitation is that it struggles with "
            "non-spherical shaped clusters.",
          d="It minimizes time and effort, because its complexity is small and it is a really efficient algorithm.",
          e="An outlier could affect the centers. It could form large, inaccurate clusters.",
          f="If K is not known, the best way to choose it is by the dataset's volume and its variance.",
          note="Score corrected from 10 to 7 on 2026-12-03 after a clearer photo (user confirmed); professor crossed parts of (e) and (f)."),
    paper(23, "kmeans", 10,
          a="1. The algorithm first clusters the values closest to the initial K points by distance. 2. It calculates the mean of "
            "each cluster, then moves the K points (centroids) to the average values of the cluster. 3. It repeats these steps until "
            "convergence. K-means measures the value of the loss function; if it starts to worsen, it stops.",
          b="mu1 = 1, mu2 = 4: C1 = {1,2}, C2 = {3,8,9,10}; (1+2)/2 = 1.5, (3+8+9+10)/4 = 30/4 = 6.6 [sic]. Round 2: mu1 = 1.5, "
            "mu2 = 6.6: C1 = {1,2,3}, C2 = {8,9,10}; centers 2 and 9. Round 3: mu1 = 2, mu2 = 9: same clusters. End of algorithm.",
          c="Because it can easily worsen with close values, it is better to run K-means multiple times with different starting "
            "points; choosing points on the edge can also give better results. K-means also suffers with embedded or irregularly "
            "shaped clusters (mostly embedded).",
          d="It aims to minimize the loss function. It may be stuck in a local minimum: if it tried to 'escape', the algorithm stops "
            "because the loss function value becomes larger. To deal with this, try multiple starting values.",
          e="It would distort it: all the values except 100 would belong to cluster one, C1 = {1,2,...}, and 100 would be its own "
            "cluster, C2 = {100}.",
          f="By experimentation: we can use evaluation metrics to measure how good our clusters are.",
          note="Left edge of (c)-(f) partly cut off in the photo."),
    # ------- papers added on 2026-12-03 from the second set of photos (not in the first 31) -------
    paper(32, "kmeans", 10,
          a="1. Randomly initialize K points, i.e. N_i (i in {1..K}), these are the centers. 2. Assign every x_i in X (i = 1..N) "
            "to its closest centroid N_i. 3. If the partition does not change, stop (or if the maximum iteration number is reached, "
            "if it is set). 4. Update each centroid: N_i := 1/|C_i| * sum of x in C_i. 5. GOTO 2.",
          b="N1(0) = 1, N2(0) = 4 => C1 = {1,2}, C2 = {3,8,9,10} (since ||1-3|| > ||4-3|| and ||1-2|| < ||4-2||). N1(1) = (1+2)/2 "
            "= 1.5, N2(1) = (3+8+9+10)/4 = 30/4 = 7.5 => C1 = {1,2,3}, C2 = {8,9,10} (||1.5-3|| < ||7.5-3|| and ||1.5-8|| > "
            "||7.5-8||). N1(2) = (1+2+3)/3 = 2, N2(2) = (8+9+10)/3 = 9 => C1 = {1,2,3}, C2 = {8,9,10} (||2-3|| < ||9-3|| and "
            "||2-8|| > ||9-8||). Partitions did not change, algorithm is stopped.",
          c="K-means is only guaranteed to converge to a local minimum; if it is badly initialized it can converge to a local "
            "minimum which is not a global minimum. One way to reduce it: run another type of clustering algorithm first, to "
            "initialize the centers. One further limitation is that the number of clusters has to be set before running the algorithm.",
          d="K-means minimizes the following objective: L(t) = 1/N * sum over i of min over j of ||x_i - N_j||_2, so L(t+1) <= L(t). "
            "It always converges, because the objective is a convex function. It may stop at a local rather than the best solution "
            "because it is only guaranteed to find a local optimum.",
          e="An outlier 100 would increase N2 substantially, and because of this smaller elements of C2 would transfer to C1.",
          f="If K is not known, it can be chosen by running K-means with multiple K values and then evaluating it with an internal "
            "index, for example the Davies-Bouldin index.",
          note="New paper (second photo set)."),
    paper(33, "kmeans", 5,
          a="1. Initialization of the centers. 2. Running the chosen distance method. 3. If the algorithm does not change -> stop. "
            "4. Else each step bring closer to the gravity center of mean between 2 clusters. 5. Repeat 2 (go to 2).",
          b="",
          c="K-means is sensitive to the initialization of centers, because if it changes the result will be different. We can "
            "reduce it by running the algorithm several times. K-Means tends to give spherical or almost spherical clusters. "
            "Non-convex shapes will be missed.",
          d="K-Means monotonically decreases the average distance between two clusters. Converges to a local minimum. If we choose "
            "a bad initialization center maybe it will get stuck in a local minimum.",
          e="Maybe it will merge with a cluster (data point) and will give bad [cut off].",
          f="We can try different K (ex.: K=1, K=2, K=3, K=4). We decide what is the best which has the higher value. Higher better.",
          note="New paper (second photo set). (b) not answered; (e) crossed by a red line; professor wrote 'higher what' next to (f)."),
    paper(34, "dbscan", 4,
          a="Core - radius. Border - if a point has fewer points than min points, and lies within the Eps-neighborhood. Noise - a "
            "point has fewer points than min points and doesn't lie within the Eps-neighborhood. Euclidean is used to [unreadable].",
          b="Resulting clusters: validation is difficult because there's no reliable source, truth, to do it.",
          c="One further limitation is high complexity, computational cost O(n^2). If Eps is much larger then density reduces so "
            "DBSCAN reduces; if it is small then DBSCAN is increasing.",
          d="K-means requires K in advance but DBSCAN doesn't. DBSCAN is not parametrized but K-means is parametrized. K-means is "
            "dependent on initialization.",
          e="K-means: higher K-means, better compact cluster; lower DBSCAN higher, better clustering. DBSCAN is sensitive, it would "
            "affect, but K-means is less sensitive.",
          f="Maybe there are not points in the neighborhood (Eps), that's why it can fail. Density-based algorithm (DBSCAN) - it "
            "works good with density.",
          note="New paper (second photo set). Professor crossed (d), (e), (f) on the question list."),
    paper(35, "dbscan", 0,
          a="DBSCAN: it doesn't need to set cluster. Can catch any shape.",
          b="A: F, G are noise. F, G: A, B, C, D are noise.",
          e="K-means: based on the number of special points (K). They represent the cluster.",
          note="New paper (second photo set); whole page crossed in red. Different text from P26, so kept as a separate student."),
]


def main() -> int:
    sys.path.insert(0, str(OUT))
    from midterm2 import PAPERS_M2, QUESTIONS_M2  # midterm 2 (Lecture 3), 5 points per question
    # Quiz 1 excluded (2026-12-05): ceiling effect, prof mean 13.6/15, no weak papers to test against.
    # from quiz1 import PAPERS_Q1, QUESTIONS_Q1  # Text Mining mini quiz 1 (versions A-D), 15 points per paper
    from gd_part2 import PAPERS_GD, QUESTIONS_GD  # gradient descent for SLR (exam part II), 10 points per paper
    from cluster_eval import PAPERS_CE, QUESTIONS_CE  # cluster evaluation (text mining test 2), 7 points per paper
    from topic_model import PAPERS_TM, QUESTIONS_TM  # topic modeling (text mining exam part 1), 10 points per paper
    from text_class import PAPERS_TC, QUESTIONS_TC  # text classification (exam part 2), 20 points per paper
    from gd_more import PAPERS_GD_MORE  # more gradient-descent papers (2026-12-06), same question as gd_part2

    questions = {name: {"exam": "midterm1", "max_points": 10, **q} for name, q in QUESTIONS.items()}
    questions.update(QUESTIONS_M2)
    # questions.update(QUESTIONS_Q1)
    questions.update(QUESTIONS_GD)
    questions.update(QUESTIONS_CE)
    questions.update(QUESTIONS_TM)
    questions.update(QUESTIONS_TC)
    records = [{"exam": "midterm1", **r} for r in PAPERS] + PAPERS_M2 + PAPERS_GD + PAPERS_CE + PAPERS_TM + PAPERS_TC + PAPERS_GD_MORE
    records = [r for r in records if r.get("professor_score") is not None]  # only instructor-marked answers (150)
    (OUT / "questions.json").write_text(json.dumps(questions, indent=2, ensure_ascii=False), encoding="utf-8")
    with (OUT / "answers.jsonl").open("w", encoding="utf-8") as handle:
        for record in sorted(records, key=lambda r: (r["exam"], r["question"], r["photo"])):
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    by_q = {}
    for record in records:
        by_q.setdefault(record["question"], []).append(record["professor_score"])
    for question, scores in by_q.items():
        marked = sorted(s for s in scores if s is not None)
        print(f"{question:16} {len(scores):2} answers, {len(marked):2} marked  scores {marked}  "
              f"mean {sum(marked) / max(len(marked), 1):.2f}")
    print(f"Wrote {OUT / 'questions.json'} and {OUT / 'answers.jsonl'} ({len(records)} answers)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
