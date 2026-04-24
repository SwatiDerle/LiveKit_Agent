Wrokflow:
Project Overview

This project is a conversational AI voice agent that interacts with users, collects their details, analyzes the conversation using AI, and sends a summary email.

⚙️ Environment Setup
Installed UV and created virtual environment
Installed dependencies (LiveKit, Gemini, dotenv, etc.)
Configured environment variables using .env.local
🤖 Workflow
1. Call Start
Agent greets the user
Asks if it's a good time to talk
2. Services Introduction
AI Solutions
Data Analytics
Cloud Services
Web Development
3. Interest Capture
Detects selected service dynamically from user speech
4. Phone Collection
Extracts phone number
Validates:
10 digits or +91 format
Starts with 6–9
5. Email Collection
Converts voice to email format
Validates:
name@domain.com
 format
Rejects test/dummy emails
🧠 AI Analysis (Gemini)
Sends transcript to Gemini
Returns:
Interest Score (0–10)
Sentiment (positive / neutral / negative)
Outcome (interested / follow-up / etc.)
📄 Summary Generation

Stores:

Selected services
Phone number
Email
Interest score
Sentiment
Outcome
📧 Email Sending
Sends summary using SMTP
Includes all collected data


# 📞 LSPL Call Summary Agent
## ⚙️ Setup Instructions

### 1. Install UV
```bash
pip install uv
2. Install Dependencies
uv pip install -r requirements.txt
3. Set Environment Variables (.env.local)

GOOGLE_API_KEY=your_key
GOOGLE_CLOUD_PROJECT=your_project
GOOGLE_CLOUD_LOCATION=us-central1

EMAIL_USER=your_email
EMAIL_PASS=your_password
EMAIL_TO=receiver_email



## 🚀 Run Command
```bash
uv run python src/CallSummary_Agent.py console