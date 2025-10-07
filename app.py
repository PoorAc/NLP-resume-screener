import streamlit as st
import pandas as pd
import tempfile
import os
from resume_matcher import ResumeMatcher
import base64

# Configure the page
st.set_page_config(
    page_title="AI Resume Matcher",
    page_icon="📄",
    layout="wide"
)

# Initialize the matcher
@st.cache_resource
def load_matcher():
    return ResumeMatcher()

matcher = load_matcher()

def main():
    st.title("📄 AI-Powered Resume Matcher")
    st.markdown("""
    Upload multiple resumes and a job description to find the best candidates automatically.
    The system analyzes skills, experience, and relevance to rank candidates.
    """)
    
    # Sidebar for job description
    st.sidebar.header("Job Description")
    job_description = st.sidebar.text_area(
        "Paste the job description here:",
        height=300,
        placeholder="Enter the complete job description including required skills, qualifications, and experience..."
    )
    
    # Main area for file uploads
    st.header("Upload Resumes")
    
    uploaded_files = st.file_uploader(
        "Choose resume files (PDF or DOCX)",
        type=['pdf', 'docx'],
        accept_multiple_files=True,
        help="You can upload multiple files at once"
    )
    
    if st.button("Analyze Resumes") and job_description and uploaded_files:
        with st.spinner("Analyzing resumes..."):
            process_resumes(job_description, uploaded_files)
    
    # Add some information sections
    with st.expander("💡 How it works"):
        st.markdown("""
        **The Resume Matcher uses advanced NLP techniques:**
        
        1. **Text Extraction**: Extracts text from PDF and DOCX files
        2. **Skill Identification**: Identifies technical and soft skills
        3. **Entity Recognition**: Extracts names, organizations, contact info
        4. **Semantic Analysis**: Uses TF-IDF and Sentence Transformers
        5. **Similarity Scoring**: Combines multiple metrics for accurate ranking
        
        **Scoring Breakdown:**
        - TF-IDF Similarity: 30% weight
        - Semantic Similarity: 70% weight
        """)
    
    with st.expander("🔍 Sample Job Description"):
        st.code("""
        We are looking for a Senior Python Developer with 5+ years of experience.
        
        Required Skills:
        - Python, Django, Flask
        - PostgreSQL, MongoDB
        - REST APIs, Microservices
        - AWS, Docker, Kubernetes
        
        Nice to Have:
        - Machine Learning experience
        - React or Angular knowledge
        - CI/CD pipelines
        
        Responsibilities:
        - Develop and maintain web applications
        - Design and implement APIs
        - Collaborate with frontend teams
        - Deploy and manage cloud infrastructure
        """)

def process_resumes(job_description: str, uploaded_files: list):
    """Process all uploaded resumes and display results"""
    
    resumes_data = []
    
    # Process each uploaded file
    for uploaded_file in uploaded_files:
        with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(uploaded_file.name)[1]) as tmp_file:
            tmp_file.write(uploaded_file.getvalue())
            tmp_path = tmp_file.name
        
        try:
            file_type = 'pdf' if uploaded_file.type == 'application/pdf' else 'docx'
            resume_data = matcher.process_resume(tmp_path, file_type)
            resume_data['filename'] = uploaded_file.name
            resumes_data.append(resume_data)
        except Exception as e:
            st.error(f"Error processing {uploaded_file.name}: {str(e)}")
        finally:
            os.unlink(tmp_path)
    
    if not resumes_data:
        st.error("No resumes were successfully processed.")
        return
    
    # Calculate similarities
    results = matcher.calculate_similarity(job_description, resumes_data)
    
    # Sort by combined score
    results.sort(key=lambda x: x['combined_score'], reverse=True)
    
    # Display results
    st.header("📊 Ranking Results")
    
    # Create results dataframe
    results_df = pd.DataFrame([
        {
            'Rank': i + 1,
            'Filename': result['filename'],
            'Overall Score': f"{result['combined_score']:.2%}",
            'TF-IDF Score': f"{result['tfidf_score']:.2%}",
            'Semantic Score': f"{result['transformer_score']:.2%}",
            'Skills Found': ', '.join(result['skills'][:5]),  # Show top 5 skills
            'Skills Count': len(result['skills'])
        }
        for i, result in enumerate(results)
    ])
    
    # Display dataframe
    st.dataframe(results_df, use_container_width=True)
    
    # Detailed view for each resume
    st.header("🔍 Detailed Analysis")
    
    for i, result in enumerate(results):
        with st.expander(f"{i+1}. {result['filename']} - Score: {result['combined_score']:.2%}"):
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.subheader("Scores")
                st.metric("Overall Score", f"{result['combined_score']:.2%}")
                st.metric("TF-IDF Score", f"{result['tfidf_score']:.2%}")
                st.metric("Semantic Score", f"{result['transformer_score']:.2%}")
            
            with col2:
                st.subheader("Skills Found")
                skills_html = ""
                for skill in result['skills'][:10]:  # Show top 10 skills
                    skills_html += f'<span style="background-color: #4CAF50; color: white; padding: 4px 8px; margin: 2px; border-radius: 12px; display: inline-block; font-size: 12px;">{skill}</span>'
                st.markdown(skills_html, unsafe_allow_html=True)
                st.write(f"Total skills identified: {len(result['skills'])}")
            
            with col3:
                st.subheader("Contact Info")
                if result['entities']['EMAIL']:
                    st.write("**Email:**", ", ".join(result['entities']['EMAIL'][:2]))
                if result['entities']['PHONE']:
                    st.write("**Phone:**", ", ".join(result['entities']['PHONE'][:2]))
                if result['entities']['ORG']:
                    st.write("**Organizations:**", ", ".join(result['entities']['ORG'][:3]))
            
            # Show text preview
            st.subheader("Text Preview")
            text_preview = result['raw_text'][:500] + "..." if len(result['raw_text']) > 500 else result['raw_text']
            st.text_area("Extracted Text", text_preview, height=150, key=f"text_{i}")
    
    # Download results as CSV
    csv = results_df.to_csv(index=False)
    st.download_button(
        label="📥 Download Results as CSV",
        data=csv,
        file_name="resume_ranking_results.csv",
        mime="text/csv"
    )

if __name__ == "__main__":
    main()