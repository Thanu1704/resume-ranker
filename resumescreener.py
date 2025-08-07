import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
st.set_page_config(page_title="Resume Ranker", layout="wide")
st.title("🔍 Resume Ranker Based on Job Description")
uploaded_file = st.file_uploader("Upload CSV with columns: Name, Resume", type=["csv"])
job_desc = st.text_area("Paste the Job Description (JD) below", height=250)
if uploaded_file and job_desc:
    df = pd.read_csv(uploaded_file)
    if 'Name' not in df.columns or 'Resume' not in df.columns:
        st.error("CSV must have 'Name' and 'Resume' columns.")
    else:
        resumes = df['Resume'].tolist()
        names = df['Name'].tolist()
        all_text = resumes + [job_desc]
        vectorizer = TfidfVectorizer(stop_words='english')
        tfidf_matrix = vectorizer.fit_transform(all_text)
        jd_vector = tfidf_matrix[-1]  
        similarities = cosine_similarity(jd_vector, tfidf_matrix[:-1]).flatten()
        result_df = pd.DataFrame({
            'Name': names,
            'Resume': resumes,
            'Match %': (similarities * 100).round(2)
        }).sort_values(by='Match %', ascending=False)
        st.subheader("📊 Ranked Candidates")
        for idx, row in result_df.iterrows():
            with st.container():
                st.markdown(f"{row['Name']}")
                st.markdown(f"Match: :green[{row['Match %']}%]")
                with st.expander("View Resume"):
                    st.write(row['Resume'])
        st.download_button(
            label="📥 Download Ranked Results as CSV",
            data=result_df.to_csv(index=False),
            file_name='ranked_resumes.csv',
            mime='text/csv'
        )