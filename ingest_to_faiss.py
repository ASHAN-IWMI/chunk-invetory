import pandas as pd
import faiss
import glob
import os
import pickle
from sentence_transformers import SentenceTransformer
import numpy as np

def main():
    # Use recursive glob to find all CSV files
    csv_files = glob.glob("**/*.csv", recursive=True)
    all_sentences = []

    print(f"Found {len(csv_files)} CSV files.")

    for file in csv_files:
        print(f"Processing {file}...")
        try:
            df = pd.read_csv(file)
        except Exception as e:
            print(f"Error reading {file}: {e}")
            continue

        # Standardize column names: strip whitespace and lowercase
        orig_cols = df.columns
        df.columns = [c.strip().lower() for c in df.columns]

        # Mapping to help identify standard columns regardless of case
        standard_mapping = {
            'area': 'area',
            'district': 'district',
            'x': 'x',
            'y': 'y'
        }

        # Identify the land type column (the one that isn't area, district, x, or y)
        standard_cols = set(standard_mapping.keys())
        type_cols = [c for c in df.columns if c not in standard_cols]

        if not type_cols:
            print(f"Warning: No land type column identified in {file}. Available: {df.columns.tolist()}. Skipping.")
            continue

        type_col = type_cols[0]

        for _, row in df.iterrows():
            area = row.get('area', 'Unknown')
            district = row.get('district', 'Unknown')
            land_type = row.get(type_col, 'Unknown')
            x = row.get('x', 'Unknown')
            y = row.get('y', 'Unknown')

            # Construct a descriptive sentence
            # We strip trailing spaces from land_type if it's a string
            if isinstance(land_type, str):
                land_type = land_type.strip()

            sentence = f"In {district}, there is a {land_type} with an area of {area} at coordinates ({x}, {y})."
            all_sentences.append(sentence)

    if not all_sentences:
        print("No data extracted. Exiting.")
        return

    print(f"Extracted {len(all_sentences)} records. Generating embeddings...")

    # Load embedding model
    model = SentenceTransformer('all-MiniLM-L6-v2')
    embeddings = model.encode(all_sentences, show_progress_bar=True)

    # Convert embeddings to float32 for FAISS
    embeddings = np.array(embeddings).astype('float32')

    # Create FAISS index
    dimension = embeddings.shape[1]
    index = faiss.IndexFlatL2(dimension)
    index.add(embeddings)

    # Save index and metadata
    faiss.write_index(index, "vector_db.index")
    with open("metadata.pkl", "wb") as f:
        pickle.dump(all_sentences, f)

    print("FAISS index and metadata saved successfully.")

if __name__ == "__main__":
    main()
