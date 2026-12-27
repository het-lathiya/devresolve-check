from sklearn.cluster import AgglomerativeClustering


def cluster_configurations():
    metric_kept = AgglomerativeClustering(n_clusters=2, affinity="manhattan", linkage="average")
    metric_lost = AgglomerativeClustering(n_clusters=2, affinity="manhattan", linkage="average")
    already_compatible = AgglomerativeClustering(n_clusters=2, metric="euclidean", linkage="ward")
    return metric_kept, metric_lost, already_compatible
