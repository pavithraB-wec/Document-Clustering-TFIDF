from sklearn.feature_extraction.text import TfidfVectorizer

def vectorize(documents):
    tfidf = TfidfVectorizer()
    tfidf_matrix = tfidf.fit_transform(documents)
    return tfidf_matrix
