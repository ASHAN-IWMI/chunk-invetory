import faiss
import pickle
from sentence_transformers import SentenceTransformer
import numpy as np

def main():
    # Load index and metadata
    index = faiss.read_index("vector_db.index")
    with open("metadata.pkl", "rb") as f:
        metadata = pickle.load(f)

    # Load model
    model = SentenceTransformer('all-MiniLM-L6-v2')

    # Define a query
    query = "Find mangrove areas in Trincomalee"
    print(f"Query: {query}")

    # Generate query embedding
    query_embedding = model.encode([query]).astype('float32')

    # Search the index
    k = 5  # Top 5 results
    distances, indices = index.search(query_embedding, k)

    print("\nTop 5 Results:")
    for idx, (dist, i) in enumerate(zip(distances[0], indices[0])):
        print(f"{idx+1}. Distance: {dist:.4f}")
        print(f"   {metadata[i]}")

if __name__ == "__main__":
    main()
