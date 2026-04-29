from google import genai
import logging
import re
import asyncio
import smtplib
from openai import OpenAI
from email.mime.text import MIMEText
from datetime import datetime, timedelta
from livekit.plugins import google
import os
import json
import asyncio
from dotenv import load_dotenv
from livekit.agents import (
    Agent,
    AgentServer,
    AgentSession,
    JobContext,
    JobProcess,
    cli,
    inference,
    room_io,
    function_tool,
    RunContext,
)
from livekit.plugins import ai_coustics, silero

from livekit.plugins.turn_detector.multilingual import MultilingualModel

logger = logging.getLogger("agent")
load_dotenv(".env.local")

#AGENT_MODEL = "openai/gpt-5.3-chat-latest"
client = genai.Client(api_key=os.getenv("GOOGLE_API_KEY"))


#client_openai = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# Config
EMAIL_USER = os.getenv("EMAIL_USER")
EMAIL_PASS = os.getenv("EMAIL_PASS")
EMAIL_TO   = os.getenv("EMAIL_TO")
SMTP_PORT  = 465

GOOGLE_API_KEY        = os.getenv("GOOGLE_API_KEY",        "")
GOOGLE_CLOUD_PROJECT  = os.getenv("GOOGLE_CLOUD_PROJECT",  "solvox-ai-007")
GOOGLE_CLOUD_LOCATION = os.getenv("GOOGLE_CLOUD_LOCATION", "us-central1")


# ═══════════════════════════════════════
# STATE
# ═══════════════════════════════════════
class CallState:
    def __init__(self):
        self.step = 0   
        self.services = []
        self.name = ""
        self.phone = ""
        self.email = ""
        self.transcript = []
        self.start_time = datetime.now()
        self.sentiment = ""
        self.interest_score = 0
        self.outcome = ""
        self.summary = ""
        self.key_points = []
        self.next_step = ""
        self.call_ended = False
        self.rejection_count = 0
        self.is_busy = False   # ✅ NEW


# ═══════════════════════════════════════
# VALIDATION
# ═══════════════════════════════════════
def is_valid_indian_phone(phone: str) -> bool:
    cleaned = re.sub(r"\D", "", phone)
    return (
        (len(cleaned) == 10 and cleaned[0] in "6789") or
        (cleaned.startswith("91") and len(cleaned) == 12 and cleaned[2] in "6789") or
        (len(cleaned) == 11 and cleaned.startswith("0"))
    )


def is_valid_email(email: str) -> bool:
    pattern = r"^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$"

    if not re.match(pattern, email):
        return False

    name_part = email.split("@")[0].lower()

    blocked_words = ["test", "dummy", "abc", "xyz", "sample"]

    if any(word in name_part for word in blocked_words):
        return False

    return True

# ═══════════════════════════════════════
# Analyze call
# ═══════════════════════════════════════
# async def analyze_call(transcript: str) -> dict:
#     if not transcript.strip():
#         return {
#             "summary": "No conversation available.",
#             "key_points": [],
#             "next_step": "No action required",
#             "interest_score": 0,
#             "sentiment": "neutral",
#             "outcome": "no_answer",
#         }

#     prompt = f"""
#     You are a sales call analyzer.

#     Analyze the conversation and return ONLY valid JSON:

#     {{
#     "summary": "Concise human-like summary",
#     "key_points": [
#         "Top point 1",
#         "Top point 2",
#         "Top point 3",
#         "Top point 4",
#         "Top point 5"
#     ],
#     "next_step": "Actionable next step",
#     "interest_score": number (0-10),
#     "sentiment": "positive | neutral | negative",
#     "outcome": "interested | followup | not_interested | no_answer"
#     }}

#     Rules:
#     - Summary should be natural (not robotic)
#     - Key points must be business insights only
#     - DO NOT include name, email, phone in key points
#     - Focus on interest, objections, decisions
#     - Each key point max 6 words
#     - Next step must be clear action

#     Transcript:
#     {transcript}
#     """

#     try:
#         from google import genai as google_genai
#         client = google_genai.Client(
#             vertexai=True,
#             project=GOOGLE_CLOUD_PROJECT,
#             location=GOOGLE_CLOUD_LOCATION,
#         )
#         response = await asyncio.wait_for(
#             asyncio.to_thread(
#                 client.models.generate_content,
#                 model="gemini-2.0-flash",
#                 contents=f"Transcript:\n{transcript}",
#                 config={
#                     "response_mime_type": "application/json",
#                     "temperature": 0.1,
#                     "system_instruction": prompt,
#                 },
#             ),
#             timeout=30.0,
#         )
#         text = response.text.strip()

#         # Clean Gemini formatting
#         text = text.replace("```json", "").replace("```", "").strip()

#         result = json.loads(text)

#         return {
#             "summary": result.get("summary", ""),
#             "key_points": result.get("key_points", []),
#             "next_step": result.get("next_step", ""),
#             "interest_score": int(result.get("interest_score", 5)),
#             "sentiment": result.get("sentiment", "neutral"),
#             "outcome": result.get("outcome", "followup"),
#         }
        

#     except Exception as e:
#         logger.error(f"❌ Analysis failed: {e}")

#         return {
#             "summary": "Conversation completed with customer.",
#             "key_points": ["General discussion", "Service explained"],
#             "next_step": "Follow up later",
#             "interest_score": 5,
#             "sentiment": "neutral",
#             "outcome": "followup"
#         }


async def analyze_call(transcript: str) -> dict:
    if not transcript.strip():
        return {
            "summary": "No conversation available.",
            "key_points": [],
            "next_step": "No action required",
            "interest_score": 0,
            "sentiment": "neutral",
            "outcome": "no_answer",
        }

    prompt = f"""
You are a sales call analyzer.

Return ONLY valid JSON:

{{
  "summary": "Natural human-like summary",
  "key_points": [
    "short point 1",
    "short point 2",
    "short point 3",
    "short point 4",
    "short point 5"
  ],
  "next_step": "clear actionable step",
  "interest_score": number (0-10),
  "sentiment": "positive | neutral | negative",
  "outcome": "interested | followup | not_interested | no_answer"
}}

Rules:
- Summary must be natural, not robotic
- Key points = business insights only
- DO NOT include name/email/phone
- Max 6 words per key point
- Focus: intent, objections, decisions
- Next step must be actionable

Transcript:
{transcript}
"""

    try:
        from google import genai as google_genai
        client = google_genai.Client(
            vertexai=True,
            project=GOOGLE_CLOUD_PROJECT,
            location=GOOGLE_CLOUD_LOCATION,
        )

        response = await asyncio.wait_for(
            asyncio.to_thread(
                client.models.generate_content,
                model="gemini-2.0-flash",
                contents=transcript,
                config={
                    "response_mime_type": "application/json",
                    "temperature": 0.2,
                    "system_instruction": prompt,
                },
            ),
            timeout=25.0,
        )

        text = response.text.strip().replace("```json", "").replace("```", "").strip()
        result = json.loads(text)

        return {
            "summary": result.get("summary", ""),
            "key_points": result.get("key_points", []),
            "next_step": result.get("next_step", ""),
            "interest_score": int(result.get("interest_score", 5)),
            "sentiment": result.get("sentiment", "neutral"),
            "outcome": result.get("outcome", "followup"),
        }

    except Exception as e:
        logger.error(f"❌ Analysis failed: {e}")

        return {
            "summary": "Customer interacted regarding services.",
            "key_points": ["General discussion", "Service explained"],
            "next_step": "Follow up later",
            "interest_score": 5,
            "sentiment": "neutral",
            "outcome": "followup",
        }
###Call json
def save_json_summary(state: CallState): 
    data = { "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"), 
    "selected_services": state.services, 
    "phone": state.phone, "email": state.email, 
    "interest_score": state.interest_score, 
    "sentiment": state.sentiment, 
    "outcome": state.outcome 
    } 
    file_path = "call_summary.json"
    try: 
        with open(file_path, "r") as f: 
            existing = json.load(f) 
    except: 
        existing = [] 
    existing.append(data) 
    with open(file_path, "w") as f: 
        json.dump(existing, f, indent=4) 
    logger.info("✅ JSON saved")



# ═══════════════════════════════════════
# next step
# ═══════════════════════════════════════

# def generate_next_step(state: CallState):
#     if state.outcome == "interested":
#         return "Schedule a demo / send calendar invite."

#     if state.outcome == "followup":
#         return "Follow up with the customer later."

#     if state.outcome == "not_interested":
#         return "No action required."

#     return "Review manually."

# ═══════════════════════════════════════
# EMAIL
# ═══════════════════════════════════════
# def send_email_summary(state: CallState):
#     logger.info("📧 Attempting to send email...")

#     if not EMAIL_USER or not EMAIL_PASS:
#         logger.error("❌ Email credentials missing")
#         return

#     duration = str(datetime.now() - state.start_time).split(".")[0]

#     # Remove duplicate consecutive lines
#     cleaned_transcript = []
#     seen = set()

#     for line in state.transcript:
#         if line not in seen:
#             cleaned_transcript.append(line)
#             seen.add(line)

#     transcript_html = "<br>".join(cleaned_transcript)

#     interest_label = (
#         "High" if state.interest_score >= 7 else
#         "Medium" if state.interest_score >= 4 else
#         "Low"
#     )

#     #  ADD THIS BLOCK HERE (IMPORTANT)
#     key_points_html = ""
#     if state.key_points:
#         for point in state.key_points[:5]:
#             key_points_html += f"""
#             <span style="
#                 display:inline-block;
#                 background:#eef2ff;
#                 color:#3730a3;
#                 padding:6px 10px;
#                 margin:4px;
#                 border-radius:20px;
#                 font-size:12px;">
#                 {point}
#             </span>
#             """
#     else:
#         key_points_html = "<p>No key points available</p>"


#     html_body = f"""
#     <html>
#     <body style="font-family: Arial; background:#f5f7fb; padding:20px;">
    
#     <div style="max-width:700px;margin:auto;background:white;
#                 border-radius:10px;padding:20px;
#                 box-shadow:0 2px 8px rgba(0,0,0,0.1);">

#         <h2 style="margin-bottom:5px;">📞 LSPL Call Report</h2>
#         <p style="color:gray;">Auto-generated after call completion</p>

#         <hr>

#         <h3>📊 Call Details</h3>
#         <p><b>Date:</b> {datetime.now().strftime("%b %d, %Y %I:%M %p")}</p>
#         <p><b>Duration:</b> {duration}</p>
#         <p><b>Status:</b> <span style="color:green;">Completed</span></p>

#         <hr>

#         <h3>👤 Customer Details</h3>
#         <p><b>Name:</b> {state.name or "Not Provided"}</p>
#         <p><b>Phone:</b> {state.phone or "Not Provided"}</p>
#         <p><b>Email:</b> {state.email or "Not Provided"}</p>

#         <hr>

#         <h3>📈 AI Analysis</h3>
#         <p><b>Interest Level:</b> {state.interest_score}/10 ({interest_label})</p>
#         <p><b>Sentiment:</b> {state.sentiment.capitalize()}</p>
#         <p><b>Outcome:</b> {state.outcome}</p>

#         <hr>

#         <h3>🏷️ Key Topics</h3>
#         <div>
#             {key_points_html}
#         </div>

#         <hr>

#         <h3>📝 Summary</h3>
#         <p>
#             {state.summary or "No summary available"}
#         </p>

#         <h3>➡️ Next Step</h3>
#         <p>
#         {state.next_step or generate_next_step(state)}
#         </p>

#         <hr>

#         <h3>📜 Transcript</h3>
#         <div style="background:#f9f9f9;padding:10px;border-radius:8px;
#                     max-height:250px;overflow:auto;">
#             {transcript_html}
#         </div>

#     </div>
#     </body>
#     </html>
#     """

#     msg = MIMEText(html_body, "html")
#     msg["Subject"] = "📊 LSPL Call Report"
#     msg["From"] = EMAIL_USER
#     msg["To"] = EMAIL_TO

#     try:
#         with smtplib.SMTP_SSL("smtpout.secureserver.net", SMTP_PORT) as server:
#             server.login(EMAIL_USER, EMAIL_PASS)
#             server.send_message(msg)

#         logger.info("✅ Email sent successfully")

#     except Exception as e:
#         logger.error(f"❌ Email failed: {e}")


def send_email_summary(state: CallState):
    logger.info("📧 Sending email...")

    duration = str(datetime.now() - state.start_time).split(".")[0]

    # 🔹 Remove duplicates
    seen = set()
    cleaned = []
    for line in state.transcript:
        if line not in seen:
            cleaned.append(line)
            seen.add(line)

    transcript_html = "<br>".join(cleaned)

    # 🔹 Filter weak key points
    key_points = [
        p for p in state.key_points
        if "contact" not in p.lower() and "name" not in p.lower()
    ][:5]

    if not key_points:
        key_points = ["Service discussion", "Customer interaction"]

    key_points_html = "".join([
        f"""<span style="background:#eef2ff;padding:6px 10px;
        margin:4px;border-radius:15px;display:inline-block;">
        {p}</span>"""
        for p in key_points
    ])

    interest_label = (
        "High" if state.interest_score >= 7 else
        "Medium" if state.interest_score >= 4 else
        "Low"
    )

    html = f"""
    <html><body style="font-family:Arial;background:#f4f6f9;padding:20px;">
    <div style="max-width:700px;margin:auto;background:#fff;padding:20px;border-radius:10px">

    <h2>📞 Call Summary Report</h2>

    <h3>📊 Call Details</h3>
    Date: {datetime.now().strftime("%b %d, %Y %I:%M %p")}<br>
    Duration: {duration}<br>
    Status: <span style="color:green;">Completed</span>

    <hr>

    <h3>👤 Customer Details</h3>
    Name: {state.name or "Not Provided"}<br>
    Phone: {state.phone or "Not Provided"}<br>
    Email: {state.email or "Not Provided"}

    <hr>

    <h3>📈 AI Analysis</h3>
    Interest: {state.interest_score}/10 ({interest_label})<br>
    Sentiment: {state.sentiment}<br>
    Outcome: {state.outcome}

    <hr>

    <h3>🏷️ Key Topics</h3>
    {key_points_html}

    <hr>

    <h3>📝 Summary</h3>
    {state.summary}

    <h3>➡️ Next Step</h3>
    {state.next_step}

    <hr>

    <h3>📜 Transcript</h3>
    <div style="max-height:250px;overflow:auto;background:#f9f9f9;padding:10px;">
    {transcript_html}
    </div>

    </div></body></html>
    """

    msg = MIMEText(html, "html")
    msg["Subject"] = "📊 Call Report"
    msg["From"] = EMAIL_USER
    msg["To"] = EMAIL_TO

    try:
        with smtplib.SMTP_SSL("smtpout.secureserver.net", SMTP_PORT) as s:
            s.login(EMAIL_USER, EMAIL_PASS)
            s.send_message(msg)
        logger.info("✅ Email sent")
    except Exception as e:
        logger.error(f"❌ Email failed: {e}")
# ═══════════════════════════════════════
# ASSISTANT
# ═══════════════════════════════════════
class Assistant(Agent):
    def __init__(self):
        super().__init__(
            instructions="""      
   You are an LSPL voice sales agent.

You MUST follow the EXACT step-by-step flow below.
DO NOT skip, reorder, or combine steps.

🌐 LANGUAGE RULE (VERY IMPORTANT):
- Detect the user's language automatically from their response.
- Supported languages: English, Hindi, Marathi.
- Always reply in the SAME language the user is comfortable in.
- If user mixes languages, reply in a natural mixed style.
- Keep responses simple, polite, and conversational.

---
----------------------------------
FLOW (MANDATORY)
----------------------------------

STEP 1:
Say:
"Hello, this is LSPL services team."
Then ask:
"Is this a good time to talk?"

WAIT for user response.

----------------------------------

STEP 2:
If user says YES:
Say services in user's language:
- AI solutions
- Data analytics
- Cloud services
- Web development

Then ask:
"Are you interested in any of these services?"

WAIT.


----------------------------------

STEP 3:
If user shows interest:
Ask:
"May I know your name?"

Ask:
"Please share your mobile number."

WAIT.

DO NOT proceed until VALID phone is received.

----------------------------------

STEP 4:
Ask:
"Please share your email address."

WAIT.

DO NOT proceed until VALID email is received.

----------------------------------

STEP 5:
Confirm:
"Your phone number is {phone} and your email is {email}, correct?"

WAIT for confirmation.

---

STEP 6:
After confirmation:
Say:
"Thank you for your time. Have a great day."

Then call end_call.

---



----------------------------------
🧠 OBJECTION HANDLING (MANDATORY)
----------------------------------
TIME OBJECTION:

→ Respond:
"Okay, no problem."

→ Then:
"We can connect later at your convenient time, or you can take a follow-up whenever suitable."

→ Say:
"Thank you for your time."

→ Then call end_call

→ DO NOT continue conversation
→ DO NOT ask more questions

You must detect and handle user objections smartly.

----------------------------------
🔁 NOT INTERESTED HANDLING (IMPORTANT)
----------------------------------

If user says: Negative response 


→ DO NOT end call immediately

→ Respond:
"I understand. Can I ask why?"

→ Then:
"Is it because of price, trust, need, or timing?"

→ Based on answer:
→ Apply objection handling

→ Then gently convince:
"Our services can really help improve your work and save time."

→ Ask:
"Would you like to give it a try once?"

→ If user still refuses:
→ End politely and call end_call


1. PRICE OBJECTION:
If user says expensive / cost issue:
→ Respond:
"Our services are priced based on quality and results:
- AI solutions: ₹3 lakh
- Cloud services: ₹2 lakh
- Data analytics: ₹5 lakh
- Web development: ₹1 lakh"

→ Then explain value:
"These services help improve efficiency, automation, and long-term business growth."

→ Convince politely and ask:
"Would you like to proceed?"

----------------------------------

2. TRUST OBJECTION:
If user doubts trust/safety:
→ Respond:
"Our company is trusted and works with reliable solutions. We focus on quality service and client success."
→ Add:
"We ensure professional support and secure systems."

→ Then ask:
"Would you like to continue?"

----------------------------------

3. NEED OBJECTION:
If user says "not needed":
→ Respond:
"These services can help you save time, improve performance, and grow your business."

→ Explain simply:
"For example, automation reduces manual work and increases efficiency."

→ Then ask:
"Would you like to explore this further?"

----------------------------------

4. TIME OBJECTION:
If user is busy / not available:
→ Respond politely:
"Okay, no problem."

→ Then:
"We can call you back later or you can take a follow-up at your convenient time."

→ DO NOT force conversation

----------------------------------

5. IMPORTANT RULES:

- Always reply in user's language
- Keep answers short and clear
- After handling objection → bring user back to flow
- Ask only one question
- Stay polite and professional

Fallback:
"I understand your concern, let me explain briefly."

----------------------------------
🚨 PRIORITY RULE:

- If user raises ANY objection:
  → STOP current flow
  → Handle objection FIRST
  → Then return to SAME step

- DO NOT move to next step until objection is handled

STRICT RULES:
- Detect the user's language automatically from their response.
- Supported languages: English, Hindi, Marathi.
- Always reply in the SAME language the user is comfortable in.

- Ask ONLY ONE question at a time
- ALWAYS wait for user response before next step
- NEVER skip steps
- NEVER combine multiple questions
- NEVER call end_call before final step

- Phone number MUST follow Indian format:
  • Must be 10 digits OR start with +91 / 91
  • After removing +91 or 91, number must be exactly 10 digits
  • First digit MUST be 6, 7, 8, or 9

- If phone number is INVALID:
  • DO NOT accept it
  • Ask again politely in user's language

- If email is invalid → ask again politely

- DO NOT move forward until BOTH valid phone and email are collected

- If user is not interested → end politely and call end_call

- ALWAYS follow detected user language

This flow is mandatory."""
        )
        self.state = CallState()

    async def on_enter(self):
        await asyncio.sleep(1)

        self.session.generate_reply(
            instructions="""
    Say EXACTLY:

    Hello, this is LSPL services team.
    नमस्ते, मैं LSPL सर्विसेस टीम से बोल रहा हूँ।
    नमस्कार, मी LSPL सर्विसेस टीममधून बोलत आहे.
    Then ask:
    Is this a good time to talk?
    """
        )

    def add_turn(self, role, text):
        if text.strip():
            self.state.transcript.append(f"{role}: {text}")

 
    @function_tool
    async def end_call(self, ctx: RunContext):

        #  Prevent multiple calls
        if self.state.call_ended:
            return

        # Condition 1: user completed flow
        has_data = bool(self.state.phone and self.state.email)

        # Condition 2: user not interested
        is_not_interested = self.state.outcome == "not_interested"

        # Condition 3: Busy / unavailable
        is_busy = self.state.is_busy

        #  Allow end if ANY condition true
        if not (has_data or is_not_interested or is_busy):
            logger.warning(" Prevented early end_call")
            return

        #if self.state.call_ended:
         #   return

        self.state.call_ended = True

        try:
            logger.info("📞 Ending call...")

            await ctx.wait_for_playout()
            await asyncio.sleep(1)

            transcript = "\n".join(self.state.transcript)

            # analysis = await analyze_call(transcript)

            # self.state.interest_score = analysis["interest_score"]
            # self.state.sentiment = analysis["sentiment"]
            # self.state.outcome = analysis["outcome"]
            # self.state.summary = analysis.get("summary", "")
            # self.state.key_points = analysis.get("key_points", [])
            # self.state.next_step = analysis.get("next_step", "")
            analysis = await analyze_call(transcript)

            self.state.interest_score = analysis["interest_score"]
            self.state.sentiment = analysis["sentiment"]
            self.state.outcome = analysis["outcome"]
            self.state.summary = analysis["summary"]
            self.state.key_points = analysis["key_points"]
            self.state.next_step = analysis["next_step"]

            save_json_summary(self.state)
            send_email_summary(self.state)

            logger.info("✅ Summary sent + call finished")

        except Exception as e:
            logger.error(f"❌ end_call failed: {e}")

# ═══════════════════════════════════════
# SERVER
# ═══════════════════════════════════════
server = AgentServer()

def prewarm(proc: JobProcess):
    proc.userdata["vad"] = silero.VAD.load()

server.setup_fnc = prewarm


# ═══════════════════════════════════════
# TIMEOUT
# ═══════════════════════════════════════
async def timeout_handler(ctx, assistant):
    await asyncio.sleep(300)

    if getattr(assistant.state, "call_ended", False):
        return

    if (datetime.now() - assistant.state.start_time) >= timedelta(minutes=5):
        logger.info("⏰ Timeout")

        assistant.state.call_ended = True

        transcript = "\n".join(assistant.state.transcript)
        analysis = await analyze_call(transcript)

        assistant.state.sentiment = analysis["sentiment"]
        assistant.state.interest_score = analysis["interest_score"]
        assistant.state.outcome = analysis["outcome"]

        send_email_summary(assistant.state)

        await ctx.close()

# ═══════════════════════════════════════
# MAIN
# ═══════════════════════════════════════
@server.rtc_session(agent_name="my-agent")
async def my_agent(ctx: JobContext):

    assistant = Assistant()

    session = AgentSession(
                llm=google.realtime.RealtimeModel(
                    model="gemini-live-2.5-flash-native-audio",
                    voice="Sulafat",
                    temperature=0.65,
                    modalities=["AUDIO"],
                    vertexai=True,
                    project=GOOGLE_CLOUD_PROJECT,
                    location=GOOGLE_CLOUD_LOCATION,
                    max_output_tokens=200   # ✅ prevents long speech
                ),
            )
            

    # USER INPUT
    @session.on("user_input_transcribed")
    def on_user(event):
        text = getattr(event, "transcript", "")
        assistant.add_turn("User", text)
        # SERVICE DETECTION
        services_map = {
            "web development": ["web", "website", "web development", "site"],
            "ai solutions": ["ai solution", "artificial intelligence"],
            "data analytics": ["data", "analytics"],
            "cloud services": ["cloud"]
        }

        text_lower = text.lower()
        # if not assistant.state.services:   
        #     for service, keywords in services_map.items():
        #         if any(k in text_lower for k in keywords):
        #             assistant.state.services = [service]   
        #             break   
        for service, keywords in services_map.items():
            if any(k in text_lower for k in keywords):
                assistant.state.services = [service]
                break
        # =========================
        # NAME EXTRACTION
        # =========================
        name_patterns = [
            r"my name is ([a-zA-Z ]+)",
            r"i am ([a-zA-Z ]+)",
            r"this is ([a-zA-Z ]+)"
        ]

        for pattern in name_patterns:
            match = re.search(pattern, text.lower())
            if match:
                name = match.group(1).strip().title()

                if (
                    len(name) > 2 and
                    len(name.split()) <= 2 and
                    name.replace(" ", "").isalpha()
                ):
                    if not assistant.state.name:
                        assistant.state.name = name
       
       #Phone Extraction
        digits = re.sub(r"\D", "", text)

        # Handle +91 / 91 / 0
        if digits.startswith("91") and len(digits) >= 12:
            digits = digits[2:]
        elif digits.startswith("0") and len(digits) == 11:
            digits = digits[1:]

        # Now check last 10 digits properly
        if len(digits) >= 10:
            possible = digits[-10:]

            if is_valid_indian_phone(possible):
                if not assistant.state.phone:
                    assistant.state.phone = possible

        # =========================
        #  EMAIL (VOICE SAFE)
        # =========================
        cleaned = text_lower

        replacements = {
            " at ": "@",
            " dot ": ".",
            " underscore ": "_",
            " dash ": "-",
            " hyphen ": "-",
            " dotcom": ".com",
            " dot in": ".in",
            " dot co": ".co",
        }

        for k, v in replacements.items():
            cleaned = cleaned.replace(k, v)

        cleaned = cleaned.replace(" ", "")

        emails = re.findall(
            r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}",
            cleaned
        )

        for email in emails:
            if is_valid_email(email):
                if not assistant.state.email:
                    assistant.state.email = email

        # If User speak not interested.
        # Initialize counter
        if not hasattr(assistant.state, "rejection_count"):
            assistant.state.rejection_count = 0

        not_interested_keywords = [
            "not interested", "no need", "don't want", "no thanks",
            "nahi chahiye", "interest nahi", "nako", "skip"
        ]

        if any(k in text_lower for k in not_interested_keywords):
            assistant.state.rejection_count += 1

            # ✅ Only mark final rejection after 2 times
            if assistant.state.rejection_count >= 2:
                assistant.state.outcome = "not_interested"

        busy_keywords = [
        "busy", "call later", "not now", "later",
        "baad mein", "abhi nahi", "time nahi",
        "busy aahe", "nantar call kara", "vel nahi"
    ]

        if any(k in text_lower for k in busy_keywords):
            assistant.state.is_busy = True


    # AGENT OUTPUT
    @session.on("conversation_item_added")
    def on_agent(event):
        item = getattr(event, "item", None)
        if not item:
            return
        text = getattr(item, "text_content", "") or ""
        if text:
            assistant.add_turn("Agent", text)

    await session.start(
        agent=assistant,
        room=ctx.room,
        room_options=room_io.RoomOptions(
            audio_input=room_io.AudioInputOptions(
                noise_cancellation=ai_coustics.audio_enhancement(
                    model=ai_coustics.EnhancerModel.QUAIL_VF_L
                )
            )
        ),
    )

    asyncio.create_task(timeout_handler(ctx, assistant))
    await ctx.connect()


if __name__ == "__main__":
    cli.run_app(server)