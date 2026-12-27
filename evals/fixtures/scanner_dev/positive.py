from sklearn.metrics import mean_squared_error as mse
import sklearn.metrics as metrics
from sklearn.preprocessing import OneHotEncoder
from sklearn.cluster import AgglomerativeClustering as Cluster
import sklearn


def evaluate(y, prediction):
    first = mse(y, prediction, squared=False)
    second = metrics.mean_squared_error(y, prediction, squared=True)
    third = round(sklearn.metrics.root_mean_squared_error(y, prediction), 2)
    encoder = OneHotEncoder(sparse=False)
    cluster = Cluster(affinity="manhattan", linkage="average", n_clusters=2)
    return first, second, third, encoder, cluster
