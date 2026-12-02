from sklearn.datasets import load_iris
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
iris = load_iris()
X = iris.data
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
model = KMeans(n_clusters=3, random_state=42, n_init=10)
model.fit(X_scaled)
labels = model.labels_
print("Cluster Labels:", labels)
print("Cluster Centers:")
print(model.cluster_centers_)
