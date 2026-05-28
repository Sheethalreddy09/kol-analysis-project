import streamlit as st
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer

st.title("KOL Analysis Dashboard")

st.write("This small app compares selected KOLs from AI-driven financial risk analytics using extracted research text and embeddings.")

kol_data = [
    {
        "name": "Paolo Giudici",
        "source": "Springer article",
        "title": "Explainable Machine Learning in Credit Risk Management",
        "focus_area": "Explainable AI in Credit Risk",
        "summary": "Works on explainable machine learning methods for credit risk management and financial analytics.",
        "confidence": 0.75
    },
    {
        "name": "Bertrand Hassani",
        "source": "MDPI article / fallback metadata",
        "title": "Credit Risk Analysis Using Machine and Deep Learning Models",
        "focus_area": "Deep Learning in Credit Risk",
        "summary": "Focuses on machine learning and deep learning models for credit risk prediction and financial regulation.",
        "confidence": 0.65
    },
    {
        "name": "Andrew W. Lo",
        "source": "PDF extraction",
        "title": "Consumer Credit Risk Models via Machine-Learning Algorithms",
        "focus_area": "Machine Learning for Consumer Credit Risk",
        "summary": "Applies machine learning techniques to predict credit card delinquency, default risk and systemic financial risk.",
        "confidence": 0.85
    }
]

df = pd.DataFrame(kol_data)

st.subheader("Extracted KOL Data")
st.dataframe(df)

combined_text = []

for i in range(len(df)):
    text = df.loc[i, "title"] + " " + df.loc[i, "focus_area"] + " " + df.loc[i, "summary"]
    combined_text.append(text)

df["combined_text"] = combined_text

model = SentenceTransformer("all-MiniLM-L6-v2")
embeddings = model.encode(df["combined_text"].tolist())

similarity_matrix = cosine_similarity(embeddings)

similarity_df = pd.DataFrame(
    similarity_matrix,
    index=df["name"],
    columns=df["name"]
)

st.subheader("Similarity Matrix")
st.dataframe(similarity_df)

df["influence_score"] = similarity_matrix.mean(axis=1)

st.subheader("Influence / Relevance Score")
st.bar_chart(df.set_index("name")["influence_score"])

st.subheader("Compare Two KOLs")

kol_1 = st.selectbox("Select first KOL", df["name"])
kol_2 = st.selectbox("Select second KOL", df["name"], index=1)

row1 = df[df["name"] == kol_1].iloc[0]
row2 = df[df["name"] == kol_2].iloc[0]

score = similarity_df.loc[kol_1, kol_2]

st.write("Similarity Score:", round(score, 3))

summary = f"""
{kol_1} focuses on {row1['focus_area']}. 
{kol_2} focuses on {row2['focus_area']}.

Both KOLs are connected to AI-driven financial risk analytics, but their focus areas are slightly different. 
The similarity score is {round(score, 3)}, which suggests how closely related their research profiles are based on extracted text.
"""

st.write(summary)