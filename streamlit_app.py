import streamlit as st
import joblib
import pandas as pd
import os

# ======================
# Load artifacts
# ======================
def load_artifacts():
    tfidf = joblib.load("artifacts/tfidf_vectorizer.joblib")
    nn = joblib.load("artifacts/nn_model.joblib")
    meta = joblib.load("artifacts/articles_meta.joblib")
    id2row = joblib.load("artifacts/id2row.joblib")
    X = joblib.load("artifacts/item_tfidf.npz")
    row2id = {v: k for k, v in id2row.items()}
    return tfidf, X, nn, meta, id2row, row2id

tfidf, X, nn, meta, id2row, row2id = load_artifacts()

# ======================
# Demo Image Mapping
# ======================
demo_images = {
    "dress": "data/images/dress.webp",
    "shirt": "data/images/image.png",
    "shoes": "data/images/shoes.webp",
    "trousers": "data/images/shopping.webp",
    "jeans": "data/images/shopping.webp",
    "jacket": "data/images/jacket.webp",
}

def get_image_path(prod_type: str, prod_group: str):
    text = f"{prod_type} {prod_group}".lower()
    for key, path in demo_images.items():
        if key in text:
            return path
    return "data/images/image.png"

# ======================
# Helper
# ======================
def similar_items_by_text(query, k, tfidf, nn, meta):
    qv = tfidf.transform([query])
    distances, indices = nn.kneighbors(qv, n_neighbors=k)
    rows = [int(idx) for idx in indices.flatten()]
    out = meta.iloc[rows].copy()
    out["similarity"] = 1 - distances.flatten()
    return out.sort_values("similarity", ascending=False)

# ======================
# Display Recommendations
# ======================
def show_recommendations(recs, title="Recommended Items"):
    st.markdown(f"<h2 style='color:#003366;'>{title}</h2>", unsafe_allow_html=True)
    
    recs = recs.head(4)
    cols = st.columns(4, gap="small")

    for col, (_, row) in zip(cols, recs.iterrows()):
        prod_name = row.get("prod_name", "Unknown Product")
        prod_type = row.get("product_type_name", "N/A")
        group = row.get("product_group_name", "N/A")
        article_id = row.get("article_id", "N/A")
        colour = row.get("colour_group_name", "Unknown")
        similarity = row.get("similarity", None)
        detail_desc = row.get("detail_desc", "")

        image_path = get_image_path(prod_type, group)

        with col:
            # Wrap image + details inside ONE card with shadow
            if os.path.exists(image_path):
                with open(image_path, "rb") as f:
                    img_bytes = f.read()

                import base64
                img_base64 = base64.b64encode(img_bytes).decode()

                st.markdown(
                    f"""
                    <div style="
                        background-color: white;
                        border-radius: 12px;
                        box-shadow: 0 6px 16px rgba(0,0,0,0.35);
                        padding: 8px;
                        margin-bottom: 12px;
                        text-align: center;
                    ">
                        <img src="data:image/png;base64,{img_base64}" style="width:100%; border-radius: 8px;"/>
                        <p style="font-weight:bold; color:black; font-size:16px; margin:6px 0;">{prod_name}</p>
                        <p style="margin:2px 0; color:black;">🆔 {article_id}</p>
                        <p style="margin:2px 0; color:black;">Type: {prod_type} | Group: {group}</p>
                        <p style="color:#0066cc; font-weight:bold; margin:2px 0;">🎨 Colour: {colour}</p>
                        {"<p style='margin:2px 0; color:black;'>Similarity: {:.2f}</p>".format(similarity) if similarity is not None else ""}
                        <p style="margin:2px 0; color:black; font-size:13px;"><b>About:</b> {detail_desc}</p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )


# ======================
# Streamlit UI
# ======================
st.set_page_config(page_title="Fashion Recommender", layout="wide")

st.markdown(
    """
    <style>
    .stApp {
        background-image: linear-gradient(to top, #614385 0%, #516395 100%);
    }
    </style>
    """,
    unsafe_allow_html=True
)

# Center the title
st.markdown("<h1 style='text-align: center; color: white;'>🛍️ Fashion Recommender System (PoC)</h1>", unsafe_allow_html=True)

# Center the search bar and button
_, center_col, _ = st.columns([1, 2, 1])
with center_col:
    query = st.text_input("Describe what you are looking for (e.g., 'red floral dress')")
    
    # Center the button using columns within the center column
    _, btn_col, _ = st.columns([1, 1, 1])
    with btn_col:
        search_clicked = st.button("Find similar items")

if search_clicked:
    if query.strip():
        recs = similar_items_by_text(query, 10, tfidf, nn, meta)  
        show_recommendations(recs, title="✨ Recommended for You")
    else:
        st.warning("Please enter a search term.")
