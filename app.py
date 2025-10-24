import streamlit as st
import re
import os
import zipfile
import tempfile
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.metrics import roc_auc_score
from sentence_transformers import CrossEncoder

# Optional imports for PDF/DOCX parsing
try:
    from PyPDF2 import PdfReader
except Exception:
    PdfReader = None

try:
    import docx
except Exception:
    docx = None

# -----------------------------
# Utility Functions
# -----------------------------
def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^\w\s]', '', text)
    return text

def extract_text_from_pdf(path):
    if PdfReader is None:
        return ""
    try:
        reader = PdfReader(path)
        text_parts = []
        for page in reader.pages:
            try:
                page_text = page.extract_text()
                if page_text:
                    text_parts.append(page_text)
            except Exception:
                continue
        return "\n".join(text_parts)
    except Exception:
        return ""

def extract_text_from_docx(path):
    if docx is None:
        return ""
    try:
        document = docx.Document(path)
        paragraphs = [p.text for p in document.paragraphs]
        return "\n".join(paragraphs)
    except Exception:
        return ""

def read_file(filepath):
    """Reads and returns text from .txt, .pdf, .docx (best-effort)."""
    if not os.path.exists(filepath):
        return ""
    ext = filepath.split('.')[-1].lower()
    try:
        if ext == 'txt':
            with open(filepath, 'r', encoding='utf-8', errors='ignore') as f:
                return f.read()
        elif ext == 'pdf':
            return extract_text_from_pdf(filepath)
        elif ext in ('doc', 'docx'):
            return extract_text_from_docx(filepath)
        else:
            return ""
    except Exception:
        return ""

def keyword_matching(jd_text, cv_text):
    jd_words = set(clean_text(jd_text).split())
    cv_words = set(clean_text(cv_text).split())
    matched = jd_words.intersection(cv_words)
    return len(matched)

def cosine_similarity_score(jd_text, cv_text):
    vectorizer = TfidfVectorizer().fit([jd_text, cv_text])
    vectors = vectorizer.transform([jd_text, cv_text])
    cosine_sim = cosine_similarity(vectors[0], vectors[1])[0][0]
    return float(cosine_sim)

@st.cache_resource
def load_cross_encoder_model():
    return CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')

def cross_encoder_similarity(jd_text, cv_text, model):
    score = model.predict([(jd_text, cv_text)])
    return float(score[0])

def evaluate_auc(y_true, y_pred):
    try:
        if len(set(y_true)) < 2:
            return None
        return roc_auc_score(y_true, y_pred)
    except Exception:
        return None

# -----------------------------
# Streamlit UI
# -----------------------------
st.set_page_config(page_title="JD-CV Matching Evaluator", layout="wide")
st.title("JD-CV Matching Evaluation App")
st.write("Upload Job Description, a ZIP of CVs (txt/pdf/docx), and the human evaluation CSV to compute AUC scores.")

with st.expander("Required libraries & notes", expanded=False):
    st.markdown(
        "- This app extracts text from PDF and DOCX files using PyPDF2 and python-docx.\n"
        "- If those libraries are not installed in your environment, PDF/DOCX parsing will be skipped (you'll see warnings).\n"
        "- Install with: `pip install PyPDF2 python-docx`."
    )

col1, col2, col3 = st.columns(3)
with col1:
    jd_file = st.file_uploader("Upload Job Description (.txt)", type=['txt'])
with col2:
    cvs_zip_file = st.file_uploader("Upload CVs ZIP (contains .txt/.pdf/.docx)", type=['zip'])
with col3:
    human_data_file = st.file_uploader("Upload Human Evaluation CSV", type=['csv'])

run_button = st.button("Run Evaluation")

if run_button:
    if not jd_file or not cvs_zip_file or not human_data_file:
        st.warning("Please upload all required files: JD (.txt), CVs (.zip), and human evaluation CSV.")
    else:
        # Read JD
        try:
            jd_text = jd_file.read().decode('utf-8')
        except Exception:
            jd_file.seek(0)
            jd_text = jd_file.read().decode('utf-8', errors='ignore')

        # Load human eval data
        human_df = pd.read_csv(human_data_file)
        human_df.columns = [c.strip().lower() for c in human_df.columns]
        if 'cv_filename' not in human_df.columns or 'label' not in human_df.columns:
            st.error("CSV must contain 'cv_filename' and 'label' columns (case-insensitive).")
        else:
            human_df['label'] = human_df['label'].astype(int)

            keyword_scores, cosine_scores, crossenc_scores = [], [], []
            y_true = []
            processed_files = []

            with tempfile.TemporaryDirectory() as temp_dir:
                cvs_dir = os.path.join(temp_dir, 'cvs')
                os.makedirs(cvs_dir, exist_ok=True)

                # Save uploaded zip to temp and extract
                zip_path = os.path.join(temp_dir, 'uploaded_cvs.zip')
                with open(zip_path, 'wb') as f:
                    f.write(cvs_zip_file.getbuffer())

                try:
                    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
                        zip_ref.extractall(cvs_dir)
                except zipfile.BadZipFile:
                    st.error("Uploaded file is not a valid zip archive.")
                    st.stop()

                model = load_cross_encoder_model()

                progress = st.progress(0)
                total = len(human_df)

                for idx, row in human_df.iterrows():
                    cv_name = row['cv_filename']
                    label = int(row['label'])
                    cv_path = os.path.join(cvs_dir, cv_name)

                    if os.path.exists(cv_path):
                        cv_text = read_file(cv_path)
                        if not cv_text.strip():
                            st.warning(f"No text extracted from: {cv_name}")
                        else:
                            keyword_scores.append(keyword_matching(jd_text, cv_text))
                            cosine_scores.append(cosine_similarity_score(jd_text, cv_text))
                            crossenc_scores.append(cross_encoder_similarity(jd_text, cv_text, model))
                            y_true.append(label)
                            processed_files.append(cv_name)
                    else:
                        st.warning(f"File listed in CSV not found inside ZIP: {cv_name}")

                    # update progress
                    progress.progress(min(int((idx+1)/total * 100), 100))

            if not processed_files:
                st.error("No valid CVs were processed. Check that filenames in CSV match files inside the ZIP and that files contain extractable text.")
            else:
                keyword_scores_np = np.array(keyword_scores)
                if keyword_scores_np.max() > 0:
                    keyword_scores_normalized = keyword_scores_np / keyword_scores_np.max()
                else:
                    keyword_scores_normalized = keyword_scores_np

                auc_keyword = evaluate_auc(y_true, keyword_scores_normalized)
                auc_cosine = evaluate_auc(y_true, cosine_scores)
                auc_crossenc = evaluate_auc(y_true, crossenc_scores)

                st.subheader("AUC Scores")
                cols = st.columns(3)
                cols[0].metric("Keyword Matching AUC", f"{auc_keyword:.4f}" if auc_keyword is not None else "N/A")
                cols[1].metric("Cosine Similarity AUC", f"{auc_cosine:.4f}" if auc_cosine is not None else "N/A")
                cols[2].metric("Cross Encoder AUC", f"{auc_crossenc:.4f}" if auc_crossenc is not None else "N/A")

                results_df = pd.DataFrame({
                    'cv_filename': processed_files,
                    'keyword_score': list(keyword_scores_np),
                    'cosine_similarity': cosine_scores,
                    'cross_encoder_similarity': crossenc_scores,
                    'human_label': y_true
                })

                st.subheader("Individual CV Scores")
                st.dataframe(results_df)

                # Allow download of results as CSV
                csv_bytes = results_df.to_csv(index=False).encode('utf-8')
                st.download_button("Download results CSV", data=csv_bytes, file_name="evaluation_results.csv", mime='text/csv')

st.info("This app supports .txt, .pdf, and .docx CVs (if the required libraries are installed).")
