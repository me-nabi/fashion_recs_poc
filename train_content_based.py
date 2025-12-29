import argparse
import os
import joblib
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import Normalizer
from scipy import sparse

def build_text_corpus(df: pd.DataFrame) -> pd.Series:
    # Columns observed in /mnt/data/articles.csv (H&M Kaggle)
    text_cols = [
        "prod_name",
        "product_type_name",
        "product_group_name",
        "graphical_appearance_name",
        "colour_group_name",
        "perceived_colour_value_name",
        "perceived_colour_master_name",
        "index_name",
        "index_group_name",
        "section_name",
        "garment_group_name",
        "detail_desc",
    ]
    parts = []
    for c in text_cols:
        if c in df.columns:
            parts.append(df[c].fillna(""))
    # Fallback to ensure not empty
    if not parts:
        raise ValueError("No expected text columns found to build corpus.")
    corpus = parts[0].astype(str)
    for p in parts[1:]:
        corpus = corpus + " " + p.astype(str)
    return corpus

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=str, default="data\articles.csv", help="Path to articles.csv")
    ap.add_argument("--outdir", type=str, default="artifacts", help="Where to save model artifacts")
    ap.add_argument("--min_df", type=int, default=5)
    ap.add_argument("--max_df", type=float, default=0.6)
    ap.add_argument("--ngram_max", type=int, default=2)
    ap.add_argument("--max_features", type=int, default=100000)
    ap.add_argument("--n_neighbors", type=int, default=50)
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    print(f"Loading data from {args.data} ...")
    df = pd.read_csv(args.data)
    # Ensure article_id exists for indexing 
    if "article_id" not in df.columns:
        raise ValueError("Expected 'article_id' column not found in dataset.")

    # Build text corpus
    print("Building text corpus ...")
    corpus = build_text_corpus(df)

    # Vectorize
    print("Fitting TF-IDF vectorizer ... this may take a few minutes depending on data size.")
    vectorizer = TfidfVectorizer(
        min_df=args.min_df,
        max_df=args.max_df,
        ngram_range=(1, args.ngram_max),
        max_features=args.max_features,
        stop_words="english"
    )
    X = vectorizer.fit_transform(corpus.values)

    # Optional L2 normalization to make cosine ~ dot product
    X = Normalizer(copy=False).fit_transform(X)

    # Fit Nearest Neighbors on item vectors
    print("Fitting Nearest Neighbors index ...")
    nn = NearestNeighbors(metric="cosine", algorithm="brute")
    nn.fit(X)

    # Save artifacts
    print("Saving artifacts ...")
    joblib.dump(vectorizer, os.path.join(args.outdir, "tfidf_vectorizer.joblib"))
    joblib.dump(nn, os.path.join(args.outdir, "nn_model.joblib"))
    meta = df[[
        "article_id",
        "prod_name",
        "product_type_name",
        "product_group_name",
        "colour_group_name",
        "index_name",
        "section_name",
        "garment_group_name",
        "detail_desc"  # <-- Add this column
    ]]
    joblib.dump(meta, os.path.join(args.outdir, "articles_meta.joblib"))
    # Save the sparse matrix efficiently
    joblib.dump(X, os.path.join(args.outdir, "item_tfidf.npz"))
    # Map from article_id to row index
    id2row = {int(article_id): idx for idx, article_id in enumerate(df["article_id"].tolist())}
    joblib.dump(id2row, os.path.join(args.outdir, "id2row.joblib"))

    print("Done. Artifacts saved to:", args.outdir)

if __name__ == "__main__":
    main()
