# 🎓 ConceptLens AI
### Turn Your Study Material into an Interactive Learning Experience                                                                                                     
                  
<p align="center">                                  
  <strong>Study Smarter. Practice Better. Prepare with Confidence.</strong>                                
</p>
                          
<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10+-blue?logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/Framework-Streamlit-FF4B4B?logo=streamlit&logoColor=white" />
  <img src="https://img.shields.io/badge/NLP-Scikit--learn-orange?logo=scikitlearn&logoColor=white" />
  <img src="https://img.shields.io/badge/API-100%25%20Local-success" />
  <img src="https://img.shields.io/badge/Project-Hackathon%202026-purple" />
</p>

---

## 💡 What is ConceptLens AI?

**ConceptLens AI** is a zero-API-key interactive study companion and viva preparation platform built with Python and Streamlit.

It transforms ordinary lecture notes, handouts, and PDF documents into an interactive learning environment where students can understand concepts, test their knowledge, practice oral examinations, and track their learning progress.

Instead of simply reading notes, students can actively interact with their study material through summaries, flashcards, intelligent question generation, document-based Q&A, and personalized practice.

**No paid LLM APIs. No API keys. No token limits. Just local NLP-powered learning.**

---

## ✨ Explore the Features

### 📚 1. Smart Study Material Processing
- Upload PDF and TXT files.
- Paste lecture notes directly.
- Load built-in sample notes for instant testing.
- Extract meaningful content from study materials.

### 🧠 2. Concept Extraction & Flashcards
- Generate concise, extractive study summaries.
- Identify important concepts and definitions.
- Explore interactive flashcards.
- Filter concepts using keywords.
- Listen to summaries and concepts using browser text-to-speech.

### 🎤 3. Interactive Viva Simulator
- Generate conceptual viva questions from uploaded material.
- Answer questions through text or voice dictation.
- Receive instant feedback and performance scores.
- Access hints and model reference answers.
- Evaluate responses using TF-IDF similarity and keyword coverage.

### 💬 4. Context-Aware Document Q&A
- Ask questions directly from uploaded study material.
- Retrieve relevant passages using TF-IDF and cosine similarity.
- Display match confidence indicators.
- Keep responses grounded in the available document content.

### 📊 5. Learning Analytics & Readiness Tracking
- Track attempted viva questions.
- Monitor average performance scores.
- Analyze concept mastery.
- Identify weak topics.
- Explore interactive visualizations with Plotly.
- Jump directly to areas that need more practice.

### 📥 6. Study Report & Export
- Compile summaries and key concepts.
- Include viva practice progress.
- Generate a structured study report.
- Save learning material for later revision.

### 🎨 7. Personalized User Interface
- Dark Mode
- Light Mode
- Vibrant Mode
- Custom CSS styling
- Interactive navigation and visual elements

---

## ⚙️ How Does It Work?

ConceptLens AI uses a local NLP pipeline instead of depending on external AI APIs.

| Component | Technology | Purpose |
|---|---|---|
| Frontend | Streamlit | Interactive application interface |
| Programming | Python | Core application logic |
| NLP Processing | Scikit-learn | TF-IDF and text similarity |
| Document Processing | PyPDF | PDF text extraction |
| Similarity Matching | Cosine Similarity | Relevant passage retrieval |
| Data Visualization | Plotly | Learning analytics |
| Voice Features | Browser Web APIs | Speech synthesis and dictation |

### 🔍 The Learning Pipeline

**Upload → Process → Understand → Practice → Analyze**

1. **Input:** Upload lecture notes, PDFs, or text.
2. **Processing:** Extract and clean document content.
3. **Understanding:** Identify important concepts and relevant passages.
4. **Practice:** Generate questions and evaluate student responses.
5. **Analysis:** Track performance and identify learning gaps.

---

## 🏗️ Project Architecture

```text
ConceptLens-AI/
│
├── app.py
│   └── Streamlit interface, navigation,
│       session state, voice controls and charts
│
├── nlp_engine.py
│   └── Local NLP processing, text extraction,
│       concept extraction, viva evaluation and Q&A
│
├── sample_notes.txt
│   └── Ready-to-use sample study material
│
├── requirements.txt
│   └── Project dependencies
│
├── .streamlit/
│   └── config.toml
│       └── Streamlit theme configuration
│
├── .gitignore
│   └── Files excluded from Git tracking
│
└── README.md
    └── Project documentation
```

---

## 🚀 Getting Started

Follow these steps to run ConceptLens AI locally.

### 1. Clone the Repository

```bash
git clone https://github.com/YOUR-USERNAME/ConceptLens-AI.git
```

```bash
cd ConceptLens-AI
```

### 2. Create a Virtual Environment (Recommended)

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

### 3. Install Dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Launch the Application

```bash
python -m streamlit run app.py
```

### 5. Open in Your Browser

```text
http://localhost:8501
```

**Windows Tip:** If Windows Application Control blocks direct execution of `pip.exe` or `streamlit.exe`, use the `python -m` commands shown above.

---

## 🎯 Who Can Benefit from ConceptLens AI?

- **University Students:** Prepare for quizzes, midterms, finals, and viva examinations.
- **Self-Learners:** Turn personal notes into interactive learning material.
- **Exam Candidates:** Practice conceptual questions and identify weak areas.
- **Educators:** Explore a practical approach to interactive study and assessment.

---

## 🔐 Why Zero-API?

Many AI-powered educational applications depend on external LLM APIs, which can introduce API costs, usage restrictions, and quota limitations.

ConceptLens AI takes a different approach.

| Traditional API-Based Apps | ConceptLens AI |
|---|---|
| External API dependency | Local NLP processing |
| API keys required | No API key required |
| Potential usage costs | No paid LLM API dependency |
| Token and quota restrictions | No external API token quotas |
| External processing | Study material processed locally |

*Note: Local processing does not mean every feature is powered by a generative AI model. ConceptLens AI uses NLP-based extraction, retrieval, and similarity techniques.*

---

## 🌟 Project Motivation & Impact

ConceptLens AI explores how practical, offline NLP techniques can make studying more interactive, accessible, and engaging without relying on expensive external AI services or API keys.

The goal is simple:

*Help students move beyond passive reading and become active participants in their own learning.*

---

## 🔮 Future Improvements

- Personalized learning recommendations.
- More advanced question difficulty levels.
- Improved semantic understanding.
- Expanded document format support.
- Detailed student performance reports.
- Additional language support.

---

## 👩‍💻 Built With

Python • Streamlit • Scikit-learn • PyPDF • Plotly • NLP

<p align="center">
  <strong>ConceptLens AI</strong><br/>
  Making Learning More Interactive, One Concept at a Time. 🎓
</p>

<p align="center">
  ⭐ If you find this project interesting, consider giving it a star!
</p>
