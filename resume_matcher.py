import fitz  # PyMuPDF
import spacy
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer
import re
from typing import List, Dict, Tuple
import docx

class ResumeMatcher:
    def __init__(self):
        self.nlp = spacy.load("en_core_web_sm")
        self.sentence_model = SentenceTransformer('all-MiniLM-L6-v2')
        self.tfidf_vectorizer = TfidfVectorizer(
            max_features=5000,
            stop_words='english',
            ngram_range=(1, 2)
        )
        
    def extract_text_from_pdf(self, pdf_path: str) -> str:
        """Extract text from PDF file"""
        try:
            doc = fitz.open(pdf_path)
            text = ""
            for page in doc:
                text += page.get_text()
            return text
        except Exception as e:
            print(f"Error reading PDF: {e}")
            return ""
    
    def extract_text_from_docx(self, docx_path: str) -> str:
        """Extract text from DOCX file"""
        try:
            doc = docx.Document(docx_path)
            text = ""
            for paragraph in doc.paragraphs:
                text += paragraph.text + "\n"
            return text
        except Exception as e:
            print(f"Error reading DOCX: {e}")
            return ""
    
    def preprocess_text(self, text: str) -> str:
        """Clean and preprocess text"""
        # Convert to lowercase
        text = text.lower()
        
        # Remove special characters and extra whitespace
        text = re.sub(r'[^a-zA-Z0-9\s]', ' ', text)
        text = re.sub(r'\s+', ' ', text)
        
        return text.strip()
    
    def extract_skills(self, text: str) -> List[str]:
        """Extract skills from text using pattern matching"""
        # Common skills database
        skills_db = {
            'programming': ['python', 'java', 'javascript', 'c++', 'c#', 'ruby', 'go', 'rust', 'swift', 'kotlin'],
            'web': ['html', 'css', 'react', 'angular', 'vue', 'django', 'flask', 'node.js', 'express'],
            'data_science': ['pandas', 'numpy', 'scikit-learn', 'tensorflow', 'pytorch', 'machine learning', 'deep learning'],
            'database': ['sql', 'mysql', 'postgresql', 'mongodb', 'redis', 'oracle'],
            'devops': ['docker', 'kubernetes', 'aws', 'azure', 'gcp', 'jenkins', 'git', 'ci/cd'],
            'soft_skills': ['communication', 'leadership', 'teamwork', 'problem solving', 'critical thinking']
        }
        
        found_skills = []
        text_lower = text.lower()
        
        for category, skills in skills_db.items():
            for skill in skills:
                if skill in text_lower:
                    found_skills.append(skill)
        
        return list(set(found_skills))
    
    def extract_entities(self, text: str) -> Dict:
        """Extract named entities using spaCy"""
        doc = self.nlp(text)
        entities = {
            'PERSON': [],
            'ORG': [],
            'GPE': [],  # Locations
            'DATE': [],
            'EMAIL': [],
            'PHONE': []
        }
        
        # Extract spaCy entities
        for ent in doc.ents:
            if ent.label_ in entities:
                entities[ent.label_].append(ent.text)
        
        # Extract email and phone using regex
        email_pattern = r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b'
        phone_pattern = r'(\+?\d{1,3}[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}'
        
        entities['EMAIL'] = re.findall(email_pattern, text)
        entities['PHONE'] = re.findall(phone_pattern, text)
        
        # Remove duplicates
        for key in entities:
            entities[key] = list(set(entities[key]))
        
        return entities
    
    def calculate_similarity(self, job_description: str, resumes: List[Dict]) -> List[Dict]:
        """Calculate similarity scores between job description and resumes"""
        
        # Prepare texts for similarity calculation
        texts = [job_description] + [resume['processed_text'] for resume in resumes]
        
        # Method 1: TF-IDF + Cosine Similarity
        tfidf_matrix = self.tfidf_vectorizer.fit_transform(texts)
        tfidf_similarities = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:]).flatten()
        
        # Method 2: Sentence Transformers
        embeddings = self.sentence_model.encode(texts)
        transformer_similarities = cosine_similarity(
            embeddings[0:1], embeddings[1:]
        ).flatten()
        
        # Combine scores (you can weight them differently)
        for i, resume in enumerate(resumes):
            resume['tfidf_score'] = float(tfidf_similarities[i])
            resume['transformer_score'] = float(transformer_similarities[i])
            resume['combined_score'] = float(
                0.3 * tfidf_similarities[i] + 0.7 * transformer_similarities[i]
            )
        
        return resumes
    
    def process_resume(self, file_path: str, file_type: str = 'pdf') -> Dict:
        """Process a single resume file"""
        if file_type.lower() == 'pdf':
            raw_text = self.extract_text_from_pdf(file_path)
        elif file_type.lower() == 'docx':
            raw_text = self.extract_text_from_docx(file_path)
        else:
            raw_text = ""  # Handle other file types as needed
        
        processed_text = self.preprocess_text(raw_text)
        skills = self.extract_skills(processed_text)
        entities = self.extract_entities(raw_text)
        
        return {
            'raw_text': raw_text,
            'processed_text': processed_text,
            'skills': skills,
            'entities': entities,
            'file_path': file_path
        }

# Example usage
if __name__ == "__main__":
    matcher = ResumeMatcher()
    
    # Example job description
    job_desc = """
    We are looking for a Python developer with experience in machine learning. 
    Required skills: Python, pandas, scikit-learn, deep learning, SQL.
    Nice to have: Django, Flask, AWS, Docker.
    """
    
    # Process a resume
    resume_data = matcher.process_resume("sample_resume.pdf")
    
    # Calculate similarity
    results = matcher.calculate_similarity(job_desc, [resume_data])
    
    print(f"Similarity Score: {results[0]['combined_score']:.2f}")
    print(f"Skills Found: {results[0]['skills']}")