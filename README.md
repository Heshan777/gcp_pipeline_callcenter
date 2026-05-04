# SLT Mobitel Call QA System 📞

An AI-powered call center quality assurance system that analyzes recorded calls using Google's Gemini 2.5 Flash model. Provides automated transcription, sentiment analysis, and compliance scoring for customer service calls in **English, Sinhala, and Tamil**.

![Version](https://img.shields.io/badge/version-1.0.0-blue)
![Python](https://img.shields.io/badge/python-3.11-green)
![React](https://img.shields.io/badge/react-18.0-blue)

---

## 📋 Table of Contents

- [Features](#-features)
- [Tech Stack](#-tech-stack)
- [Architecture](#-architecture)
- [Installation](#-installation)
- [Configuration](#-configuration)
- [Usage](#-usage)
- [API Documentation](#-api-documentation)
- [Deployment](#-deployment)

---

## ✨ Features

### Core Capabilities
- 🎤 **Multi-language Transcription** - Supports English, Sinhala, Tamil, and mixed-language calls
- 😊 **Sentiment Analysis** - VADER-based sentiment analysis with translation support
- 📊 **Automated QA Scoring** - 16-criteria scorecard based on SLT Mobitel standards
- 📈 **Real-time Dashboard** - Monitor agent performance and call analytics
- 📄 **PDF Reports** - Generate detailed call analysis reports with Unicode support
- 🔍 **Advanced Search & Filters** - Filter by date, language, sentiment, and audio filename

### Technical Features
- ⚡ **Parallel Batch Processing** - Process multiple audio files simultaneously
- 📦 **Size-tier Processing** - Optimized processing order (smallest files first)
- 💾 **AWS Integration** - S3 storage and DynamoDB for scalable data management
- 🔄 **Real-time Progress Tracking** - Live updates during batch processing
- 🎯 **Smart Caching** - Deterministic scorecard caching for identical audio
- 🌐 **Multi-format Export** - Download reports as CSV or Excel

---

## 🛠 Tech Stack

### Backend
- **Flask** - Python web framework
- **Google Gemini 2.5 Flash** - AI model for transcription and analysis
- **librosa** - Audio processing and duration extraction
- **noisereduce** - Audio noise reduction
- **VADER Sentiment** - Sentiment analysis
- **AWS SDK (boto3)** - Cloud storage integration
- **ReportLab** - PDF generation with Unicode support

### Frontend
- **React 18** - UI framework
- **Lucide React** - Icon library
- **Axios** - HTTP client
- **SheetJS (xlsx)** - Excel file generation

### Infrastructure
- **AWS S3** - Audio file storage
- **AWS DynamoDB** - Call analytics database
- **Docker** (optional) - Containerization
- **Redis + Celery** (optional) - Task queue for async processing

---

## 🏗 Architecture
```
┌─────────────┐         ┌──────────────┐         ┌─────────────┐
│   React     │────────▶│   Flask API  │────────▶│   Gemini    │
│  Frontend   │         │   (Python)   │         │  2.5 Flash  │
└─────────────┘         └──────────────┘         └─────────────┘
                               │
                               ├──────────────┐
                               ▼              ▼
                        ┌─────────────┐  ┌─────────────┐
                        │   AWS S3    │  │  DynamoDB   │
                        │   (Audio)   │  │ (Analytics) │
                        └─────────────┘  └─────────────┘
```

**Processing Flow:**
1. User uploads audio file(s)
2. Audio stored temporarily, fingerprint generated
3. Gemini transcribes audio in original language
4. VADER analyzes sentiment (with translation if needed)
5. Gemini generates QA scorecard based on 16 criteria
6. Results stored in DynamoDB, audio in S3
7. Real-time dashboard displays analytics

---

## 📦 Installation

### Prerequisites
- Python 3.11+
- Node.js 18+
- AWS Account (for S3 and DynamoDB)
- Google Gemini API Key

### Backend Setup
```bash
# Clone repository
git clone https://github.com/your-org/slt-call-qa-system.git
cd slt-call-qa-system

# Create virtual environment
cd backend
python -m venv venv

# Activate virtual environment
# Windows:
venv\Scripts\activate
# Linux/Mac:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Create .env file
cp .env.example .env
# Edit .env with your credentials
```

### Frontend Setup
```bash
cd frontend
npm install
```

---

## ⚙️ Configuration

### Backend `.env` File
```env
# Google Gemini API
GEMINI_API_KEY=your_gemini_api_key_here

# AWS Configuration
AWS_ACCESS_KEY_ID=your_aws_access_key
AWS_SECRET_ACCESS_KEY=your_aws_secret_key
AWS_REGION=ap-south-1
S3_BUCKET_NAME=slt-call-qa-storage
DYNAMODB_TABLE=CallAnalytics

# Batch Processing (Optional)
MAX_UPLOAD_SIZE_MB=1024
MAX_BATCH_WORKERS=10
ENABLE_DENOISE=false
BATCH_SIZE_TIERS_MB=5,10,15
```

### AWS Setup

1. **Create S3 Bucket:**
```bash
aws s3 mb s3://slt-call-qa-storage --region ap-south-1
```

2. **Create DynamoDB Table:**
```bash
aws dynamodb create-table \
    --table-name CallAnalytics \
    --attribute-definitions AttributeName=call_id,AttributeType=S \
    --key-schema AttributeName=call_id,KeyType=HASH \
    --billing-mode PAY_PER_REQUEST \
    --region ap-south-1
```

---

## 🚀 Usage

### Development Mode

**Terminal 1 - Backend:**
```bash
cd backend
source venv/bin/activate  # or venv\Scripts\activate on Windows
python app.py
```

**Terminal 2 - Frontend:**
```bash
cd frontend
npm run dev
```

Access at: `http://localhost:3000`

### Using the System

1. **Upload Audio Files**
   - Navigate to "Analyze" tab
   - Drag & drop or select audio files (.wav, .mp3, .m4a, .ogg, .flac, .aac)
   - Supports single or batch upload (up to 1GB total)

2. **View Results**
   - Real-time progress tracking during processing
   - View detailed analysis including transcription, sentiment, and QA scores
   - Download PDF reports

3. **Dashboard Analytics**
   - Filter by date range, audio filename
   - View overall statistics and trends
   - Export data as CSV or Excel

---

## 📡 API Documentation

### Upload Audio
```http
POST /upload
Content-Type: multipart/form-data

audio_files: File[]
agent_name: string (optional)
```

**Response:**
```json
{
  "success": true,
  "job_id": "uuid-here",
  "status": "processing",
  "accepted_files": 5,
  "tier_plan": [...]
}
```

### Check Job Status
```http
GET /api/upload/{job_id}
```

**Response:**
```json
{
  "success": true,
  "status": "processing",
  "progress_percent": 75.5,
  "completed_files": 3,
  "total_files": 4,
  "files": [...],
  "results": [...]
}
```

### Get All Calls
```http
GET /api/calls?start_date=2026-01-01&end_date=2026-02-19&search=audio_name
```

### Get Call Details
```http
GET /api/call/{call_id}
```

### Generate PDF Report
```http
POST /api/generate-pdf
Content-Type: application/json

{
  "result": { /* call analysis data */ },
  "original_filename": "call_recording.mp3"
}
```

---

## 🌐 Deployment

### Docker Deployment
```bash
# Build and run
docker-compose up --build

# Or for production
docker-compose -f docker-compose.prod.yml up -d
```

### Manual Deployment (AWS EC2)
```bash
# Install dependencies
sudo apt-get update
sudo apt-get install python3.11 python3-pip nodejs npm

# Clone and setup
git clone https://github.com/org/repo-name.git
cd slt-call-qa-system

# Backend
cd backend
python3.11 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# Frontend
cd ../frontend
npm install
npm run build

# Run with PM2
pm2 start app.py --name slt-backend --interpreter python3
pm2 start npm --name slt-frontend -- start
```

---

## 📊 QA Scorecard Criteria

The system evaluates calls based on 16 criteria (100 points total):

1. Standards Usage Throughout Call (3 points)
2. IVR C Sat Script Compliance (1 point)
3. Answering Promptness (6 points)
4. Question Asking & Understanding (8 points)
5. Information Accuracy (10 points)
6. Process Adherence (10 points)
7. Complaint Handling (4 points)
8. Hold Management (6 points)
9. Agent Patience (4 points)
10. Listening Skills (6 points)
11. Call Flow (6 points)
12. Information Search Speed (4 points)
13. Professionalism (6 points)
14. Clarity (8 points)
15. Customer Service Attitude (8 points)
16. First Call Resolution (10 points)

**Mandatory Script Compliance:**
- Greeting usage
- Hold handling (prior notice + <45s + thank on return)
- Pre-close usage
- Ending + CSAT transfer
- Sir/Madam usage
- Apology usage when needed
