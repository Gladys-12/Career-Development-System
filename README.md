## Career Development System

Career Development System is a full-stack AI-assisted platform for personalized career guidance. It supports age-specific assessment flows, psychometric profiling, peer benchmarking, adaptive roadmaps, progress tracking, resume analysis, chatbot guidance, and PDF report export.

### Stack
- **Frontend**: React + Vite + Chart.js
- **Backend**: Flask + SQLAlchemy + scikit-learn + Pandas
- **Database**: SQLite by default, MySQL supported through `DATABASE_URL`

### Current Features
- **Age-gated assessments**
  - `< 14`: junior explorer flow
  - `14-18`: teen academic guidance flow
  - `19+`: adult professional guidance flow
- **Age-specific dashboards**
  - junior adventure dashboard
  - teen academic growth dashboard
  - adult professional career dashboard
- **Psychometric profiling**
  - Random Forest classifier trained from a bundled RIASEC-style dataset
  - model confidence and evaluation metrics shown in the UI
- **Peer benchmarking**
  - K-Means clustering using age group and skill levels
  - peer band, strong areas, and skill gaps
- **Adaptive roadmap**
  - different roadmap steps for junior, teen, and adult users
  - timeline dates, duration, resources, and project ideas
  - progress states: `completed`, `current`, `upcoming`
  - check-off buttons and progress bars
- **Progress tracking**
  - assessment history across retakes
  - weekly goals and streaks
- **Resume analyzer**
  - paste resume text or upload `.pdf` / `.txt`
  - fit score, matched skills, missing skills, gaps, and recommendations
- **Context-aware chatbot**
  - uses roadmap, goals, assessment history, and benchmarking context
- **PDF export**
  - downloadable career report with profile, traits, benchmarking, roadmap, goals, and history

### Project Structure
- `backend/`
  Flask API, ML pipeline, database models, schema, and seed script
- `backend/data/`
  bundled psychometric training dataset
- `frontend/`
  React app with age-specific assessments and dashboards

### Backend Setup
1. Open a terminal in the backend folder:

```bash
cd backend
```

2. Create and activate a virtual environment:

```bash
python -m venv venv
venv\Scripts\activate
```

3. Install dependencies:

```bash
pip install -r requirements.txt
```

4. Seed the database:

```bash
python seed_db.py
```

5. Start the Flask server:

```bash
flask --app app run --debug
```

The backend runs at `http://localhost:5000`.

### Frontend Setup
1. Open another terminal in the frontend folder:

```bash
cd frontend
```

2. Install packages and start Vite:

```bash
npm install
npm run dev
```

The frontend usually runs at `http://localhost:5173`.

### Database Notes
- The project uses SQLite by default through `backend/config.py`
- If you want MySQL instead, set:

```bash
set DATABASE_URL=mysql+pymysql://root:mysql@localhost:3306/career_dev_db
```

- If you added new features and your old local DB schema is outdated, recreate the local DB:

```bash
del career_dev.db
python seed_db.py
```

### Main API Areas
- `/api/register`
- `/api/login`
- `/api/submit-assessment`
- `/api/dashboard`
- `/api/roadmap-step-status`
- `/api/weekly-goals`
- `/api/weekly-goals/progress`
- `/api/chatbot`
- `/api/chat-history`
- `/api/resume-analyze`
- `/api/export-report`

### Database Schema
The schema currently includes:
- `users`
- `skills`
- `results`
- `roadmaps`
- `chat_messages`
- `weekly_goals`

See `backend/schema.sql` for the full structure.

### Machine Learning Notes
- Psychometric model: Random Forest classifier
- Training dataset: `backend/data/psychometric_training.csv`
- Benchmarking model: K-Means clustering
- Roadmap engine: rule-based plus profile-aware recommendation logic

### Demo Flow
For a clean demo:
1. Register or log in
2. Complete an age-appropriate assessment
3. Open the personalized dashboard
4. Show roadmap progress and weekly goals
5. Demonstrate the chatbot
6. Demonstrate the resume analyzer
7. Export the PDF report

### Requirements
Current backend requirements include:
- Flask
- Flask-Cors
- SQLAlchemy
- scikit-learn
- pandas
- numpy
- python-dotenv
- pymysql
- reportlab
- pypdf
