# ============================================================
#  AI Resume Screener - Python Flask Backend
#  Run: python resume_backend.py
#  Then open resume_screener_gui.html in browser
# ============================================================

from flask import Flask, request, jsonify
from flask_cors import CORS
import re
import io

try:
    import PyPDF2
    PDF_OK = True
except ImportError:
    PDF_OK = False
    print("⚠️  PyPDF2 not found. Run: pip install PyPDF2")

try:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
    ML_OK = True
except ImportError:
    ML_OK = False
    print("⚠️  scikit-learn not found. Run: pip install scikit-learn")

app = Flask(__name__)
CORS(app)

# ============================================================
#  Skills List
# ============================================================
SKILLS_LIST = [
    "python", "java", "c++", "javascript", "sql", "machine learning",
    "deep learning", "nlp", "tensorflow", "pytorch", "keras", "scikit-learn",
    "pandas", "numpy", "matplotlib", "data analysis", "data science",
    "html", "css", "react", "nodejs", "flask", "django", "fastapi",
    "git", "github", "docker", "kubernetes", "aws", "azure", "gcp",
    "excel", "tableau", "power bi", "r", "matlab", "spark", "hadoop",
    "speech recognition", "pyttsx3", "arduino", "robotics", "automation",
    "opencv", "communication", "teamwork", "leadership", "problem solving",
    "time management", "project management", "critical thinking",
    "effective communication", "public relations", "agile", "scrum",
    "linux", "rest api", "mongodb", "postgresql", "mysql", "firebase"
]

# ============================================================
#  Resume Improvement Suggestion Rules
# ============================================================
SUGGESTION_RULES = [
    {
        "check": lambda t: "github" not in t,
        "tip": "GitHub link add karo — recruiters sabse pehle yahi dekhte hain.",
        "example": "github.com/yourname → projects showcase ke liye must hai",
        "priority": "high"
    },
    {
        "check": lambda t: "linkedin" not in t,
        "tip": "LinkedIn URL add karo contact section mein.",
        "example": "linkedin.com/in/yourname",
        "priority": "high"
    },
    {
        "check": lambda t: not any(s in t for s in ["python","java","sql","html","javascript","c++"]),
        "tip": "Dedicated Technical Skills section add karo.",
        "example": "Languages: Python, SQL | Libraries: pandas, scikit-learn | Tools: Git",
        "priority": "high"
    },
    {
        "check": lambda t: not re.search(r'\d+\s*(students?|users?|projects?|%|hours?|days?|months?|years?)', t),
        "tip": "Numbers add karo achievements mein — quantify your impact.",
        "example": '"Trained 30+ students in robotics" ya "Reduced load time by 40%"',
        "priority": "medium"
    },
    {
        "check": lambda t: "github.com" not in t and "project" in t,
        "tip": "Project links add karo — GitHub ya live demo URL zaroor ho.",
        "example": "Voice Assistant | Python | github.com/yourname/chloe",
        "priority": "medium"
    },
    {
        "check": lambda t: not any(w in t for w in ["profile","summary","objective","about"]),
        "tip": "Professional Summary add karo — 2-3 lines mein khud ko pitch karo.",
        "example": "BTech CSE student with hands-on ML & Python experience. Seeking internship in AI/ML.",
        "priority": "medium"
    },
    {
        "check": lambda t: len(t.split()) < 200,
        "tip": "Resume bahut chhota hai — projects aur experience mein zyada detail do.",
        "example": "Har project mein: Tech used + Problem solved + Impact/Result",
        "priority": "medium"
    },
    {
        "check": lambda t: not re.search(r'20\d\d', t),
        "tip": "Education mein graduation year clearly likho.",
        "example": "BTech CSE — Chandigarh Group of Colleges | 2024-2027",
        "priority": "low"
    },
    {
        "check": lambda t: len(re.findall(r'project', t)) <= 1,
        "tip": "Sirf ek project hai — kam se kam 2-3 projects add karo.",
        "example": "Resume Screener, Fake News Detector, Voice Assistant — sab add karo!",
        "priority": "low"
    },
    {
        "check": lambda t: not any(w in t for w in ["intern","internship","training"]),
        "tip": "Internship ya training experience nahi dikh raha — add karo agar hai.",
        "example": "Data Science Intern | XYZ Company | June 2024 - Aug 2024",
        "priority": "low"
    },
    {
        "check": lambda t: "certification" not in t and "certified" not in t and "course" not in t,
        "tip": "Online certifications add karo — Coursera, Udemy, Google certs value add karte hain.",
        "example": "Python for Data Science — Coursera (2024)",
        "priority": "low"
    },
]

# ============================================================
#  Helper Functions
# ============================================================

def clean_text(text):
    text = text.lower()
    text = re.sub(r'\s+', ' ', text)
    text = re.sub(r'[^a-z0-9\s]', '', text)
    return text.strip()

def extract_skills(text):
    t = text.lower()
    return [skill for skill in SKILLS_LIST if skill in t]

def calculate_match_score(resume_text, jd_text):
    if ML_OK:
        r = clean_text(resume_text)
        j = clean_text(jd_text)
        vectorizer = TfidfVectorizer()
        vectors = vectorizer.fit_transform([r, j])
        score = cosine_similarity(vectors[0], vectors[1])[0][0]
        return round(float(score) * 100, 1)
    else:
        r_words = set(clean_text(resume_text).split())
        j_words = set(clean_text(jd_text).split())
        overlap = len(r_words & j_words)
        total = len(j_words) if j_words else 1
        return round((overlap / total) * 100, 1)

def get_suggestions(resume_text):
    t = resume_text.lower()
    suggestions = []
    for rule in SUGGESTION_RULES:
        if rule["check"](t):
            suggestions.append({
                "tip": rule["tip"],
                "example": rule["example"],
                "priority": rule["priority"]
            })
    order = {"high": 0, "medium": 1, "low": 2}
    suggestions.sort(key=lambda x: order.get(x["priority"], 3))
    return suggestions

def extract_pdf_text(pdf_bytes):
    if not PDF_OK:
        return None, "PyPDF2 not installed. Run: pip install PyPDF2"
    try:
        reader = PyPDF2.PdfReader(io.BytesIO(pdf_bytes))
        text = ""
        for page in reader.pages:
            text += (page.extract_text() or "") + "\n"
        return text.strip(), None
    except Exception as e:
        return None, str(e)

# ============================================================
#  API Routes
# ============================================================

@app.route('/health', methods=['GET'])
def health():
    return jsonify({
        "status": "running",
        "ml_available": ML_OK,
        "pdf_available": PDF_OK,
        "message": "Resume Screener Backend Ready!"
    })

@app.route('/extract-pdf', methods=['POST'])
def extract_pdf():
    if 'pdf' not in request.files:
        return jsonify({"error": "PDF file nahi mili"}), 400
    pdf_file = request.files['pdf']
    if not pdf_file.filename.endswith('.pdf'):
        return jsonify({"error": "Sirf .pdf files allowed hain"}), 400
    pdf_bytes = pdf_file.read()
    text, error = extract_pdf_text(pdf_bytes)
    if error:
        return jsonify({"error": error}), 500
    return jsonify({
        "text": text,
        "characters": len(text),
        "words": len(text.split())
    })

@app.route('/analyze', methods=['POST'])
def analyze():
    data = request.get_json()
    if not data:
        return jsonify({"error": "JSON body required"}), 400

    resume_text = data.get('resume_text', '').strip()
    jd_text = data.get('jd_text', '').strip()

    if not resume_text:
        return jsonify({"error": "resume_text required"}), 400
    if not jd_text:
        return jsonify({"error": "jd_text required"}), 400

    score = calculate_match_score(resume_text, jd_text)
    resume_skills = extract_skills(resume_text)
    jd_skills = extract_skills(jd_text)
    matching_skills = [s for s in resume_skills if s in jd_skills]
    missing_skills = [s for s in jd_skills if s not in resume_skills]
    suggestions = get_suggestions(resume_text)
    word_count = len(resume_text.split())

    if score >= 60:
        status = "shortlisted"
        verdict = "Shortlisted"
    elif score >= 35:
        status = "borderline"
        verdict = "Borderline"
    else:
        status = "rejected"
        verdict = "Not Shortlisted"

    return jsonify({
        "score": score,
        "status": status,
        "verdict": verdict,
        "matching_skills": matching_skills,
        "missing_skills": missing_skills,
        "all_resume_skills": resume_skills,
        "suggestions": suggestions,
        "suggestion_count": len(suggestions),
        "word_count": word_count,
        "ml_used": ML_OK
    })

@app.route('/suggestions-only', methods=['POST'])
def suggestions_only():
    data = request.get_json()
    resume_text = data.get('resume_text', '').strip()
    if not resume_text:
        return jsonify({"error": "resume_text required"}), 400
    suggestions = get_suggestions(resume_text)
    return jsonify({"suggestions": suggestions, "count": len(suggestions)})

# ============================================================
#  Start Server
# ============================================================
if __name__ == '__main__':
    print("\n" + "="*55)
    print("   Resume Screener Backend Starting...")
    print("="*55)
    print(f"   ML (scikit-learn): {'Ready' if ML_OK else 'Not installed — pip install scikit-learn'}")
    print(f"   PDF (PyPDF2):      {'Ready' if PDF_OK else 'Not installed — pip install PyPDF2'}")
    print("\n   Server: http://localhost:5000")
    print("   Health: http://localhost:5000/health")
    print("\n   Ab GUI open karo: resume_screener_gui.html")
    print("="*55 + "\n")
    app.run(debug=True, port=5000, host='0.0.0.0')
