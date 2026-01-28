from sklearn.cluster import KMeans

def cluster_documents(tfidf_matrix, k=3):
    model = KMeans(n_clusters=k, random_state=42)
    model.fit(tfidf_matrix)
    return model.labels_
