import os
from preprocessing import clean_text
from tfidf_vectorizer import vectorize
from clustering import cluster_documents

# -------------------------------
# Step 1: Read documents
# -------------------------------
documents = []
filenames = []

for file in os.listdir("dataset"):
    file_path = os.path.join("dataset", file)
    if file.endswith(".txt"):
        with open(file_path, "r", encoding="utf-8") as f:
            text = clean_text(f.read())
            documents.append(text)
            filenames.append(file)

# -------------------------------
# Step 2: TF-IDF Vectorization
# -------------------------------
tfidf_matrix = vectorize(documents)

# -------------------------------
# Step 3: Clustering
# -------------------------------
labels = cluster_documents(tfidf_matrix, k=3)

# -------------------------------
# Step 4: Save Output
# -------------------------------
os.makedirs("output", exist_ok=True)

with open("output/clustered_output.txt", "w") as f:
    for i in range(len(labels)):
        result = f"{filenames[i]} --> Cluster {labels[i]}"
        print(result)
        f.write(result + "\n")

# -------------------------------
# End of Program
# -------------------------------
print("\n✅ Clustering completed successfully!")
print("📁 Output saved in: output/clustered_output.txt")
