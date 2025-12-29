# 🛍️ Fashion Recommender System (PoC)

A content-based fashion recommendation system built with Python and Streamlit that helps users discover similar fashion items based on text descriptions or product similarity.

## 📖 Description

This project implements a content-based recommendation system for fashion items. Users can search for products using natural language descriptions (e.g., "red floral dress") or find similar items based on existing products. The system uses TF-IDF vectorization and Nearest Neighbors algorithm to compute similarity between fashion items based on their attributes such as product type, color, description, and category.

## 🔮 How It Works

1. **TF-IDF Vectorization**: Text features (product name, type, color, description, etc.) are extracted and converted into numerical vectors using Term Frequency-Inverse Document Frequency (TF-IDF)
2. **Nearest Neighbors Algorithm**: Similarity between items is computed using cosine distance in the TF-IDF feature space
3. **Content-Based Filtering**: Recommendations are generated based on product attributes rather than user behavior
4. **Real-time Search**: User queries are vectorized on-the-fly and matched against the pre-computed item vectors to find the most similar products
5. **Similarity Scoring**: Each recommendation comes with a similarity score (0-1) indicating how closely it matches the query

## ✨ Features

- **Text-Based Search**: Find fashion items by describing what you're looking for (e.g., "red floral dress")
- **Content-Based Recommendations**: Get similar items based on product attributes
- **Interactive UI**: Beautiful gradient background with responsive card-based layout
- **Product Details**: View comprehensive information including type, group, color, and descriptions
- **Visual Display**: Product images with shadow effects for better aesthetics
- **Similarity Scores**: See how closely recommended items match your search

## 🚀 Technologies Used

- **Python 3.10**
- **Streamlit**: Web application framework
- **scikit-learn**: TF-IDF vectorization and Nearest Neighbors
- **pandas**: Data manipulation
- **scipy**: Sparse matrix operations
- **joblib**: Model serialization

## 📁 Project Structure

```
fashion_recs_poc/
├── streamlit_app.py          # Main Streamlit application
├── train_content_based.py    # Training script for content-based model
├── requirement.txt            # Python dependencies
├── artifacts/                 # Trained models and preprocessed data
│   ├── articles_meta.joblib
│   ├── id2row.joblib
│   ├── item_tfidf.npz
│   ├── nn_model.joblib
│   └── tfidf_vectorizer.joblib
├── data/
│   ├── articles.csv          # Fashion articles dataset
│   └── images/               # Product images
└── README.md
```

## 🔧 Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/YOUR_USERNAME/fashion_recs_poc.git
   cd fashion_recs_poc
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirement.txt
   ```

3. **Prepare the data**
   - Place your `articles.csv` dataset in the `data/` folder
   - Add product images to `data/images/`

4. **Train the model**
   ```bash
   python train_content_based.py
   ```
   This will generate the required artifacts in the `artifacts/` folder.

## 🎯 Usage

1. **Run the Streamlit app**
   ```bash
   streamlit run streamlit_app.py
   ```

2. **Search for items**
   - Enter a description in the search bar (e.g., "blue jeans", "formal shirt")
   - Click "Find similar items"
   - Browse the recommended products

## 📊 Dataset

The project uses a fashion articles dataset with the following columns:
- `article_id`: Unique product identifier
- `prod_name`: Product name
- `product_type_name`: Type of product
- `product_group_name`: Product category group
- `colour_group_name`: Color information
- `detail_desc`: Product description
- `index_name`, `section_name`, `garment_group_name`: Additional metadata

## 🎨 UI Features

- **Gradient Background**: Purple gradient for modern aesthetics
- **Centered Layout**: Title, search bar, and button are centered
- **Product Cards**: White cards with shadow effects
- **Responsive Grid**: 4-column layout for recommendations
- **Image Display**: Properly scaled product images with shadows

##  Requirements

```
streamlit
pandas
scikit-learn
scipy
joblib
```

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## 📄 License

This project is a Proof of Concept (PoC) for educational purposes.

## 👤 Author

Your Name

## 🙏 Acknowledgments

- Fashion dataset providers
- Streamlit community
- scikit-learn documentation

---

**Note**: This is a Proof of Concept (PoC) project. For production use, consider:
- Adding user authentication
- Implementing collaborative filtering
- Using a vector database for scalability
- Adding more robust error handling
- Implementing caching strategies
