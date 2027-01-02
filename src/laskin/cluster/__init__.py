"""laskin.cluster: k-means++, fuzzy k-means, DBSCAN and distance functions.

Own code on NumPy, with ``scipy.spatial`` for neighbour searches and distances. ``kmeans``
(k-means++ seeding) and ``fuzzy_kmeans`` use Euclidean distance and take an explicit
``numpy.random.Generator``, so the same seed gives the same clusters. ``dbscan`` labels noise
points ``-1`` and is the only function that accepts a custom distance callable. Asking for more
clusters than points raises ``ValueError``.
"""
from laskin.cluster._dbscan import DBSCANResult, dbscan, distance_matrix
from laskin.cluster._kmeans import FuzzyKMeansResult, KMeansResult, fuzzy_kmeans, kmeans

__all__ = [
    "DBSCANResult",
    "FuzzyKMeansResult",
    "KMeansResult",
    "dbscan",
    "distance_matrix",
    "fuzzy_kmeans",
    "kmeans",
]
