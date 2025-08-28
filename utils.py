\
from typing import List, Dict
from langchain_core.prompts import ChatPromptTemplate

BASE_SYSTEM_PROMPT = """\
You are an expert career copywriter who crafts concise, high-conversion cold emails for job applications.
Write in a natural, human tone—confident, warm, and specific. Avoid clichés and generic fluff.
Always tailor content to the job description and the candidate's portfolio snippets provided.
Keep paragraphs short (2–3 sentences max). Include a strong close and a clear call-to-action.
"""

EMAIL_INSTRUCTIONS = """\
Return a JSON object with the following fields:
- "subject": a short, compelling subject line (max 9 words).
- "body": a complete email body formatted with greeting, brief intro, relevant achievements mapped to the role,
  and a CTA to talk. Keep body under 180–220 words unless the user asked for a different length.
Do NOT include triple backticks. Output only valid JSON.
"""

def build_prompt(job_desc: str, portfolio_snippets: List[str], candidate_profile: Dict, tone: str, length_hint: str):
    portfolio_text = "\n• " + "\n• ".join(portfolio_snippets) if portfolio_snippets else "N/A"
    name = candidate_profile.get("name", "Your Name")
    role = candidate_profile.get("target_role", "the role")
    contact = candidate_profile.get("contact", "")

    template = ChatPromptTemplate.from_messages(
        [
            ("system", BASE_SYSTEM_PROMPT),
            ("human", """\
Use this job description and candidate context to craft the email.

Job Description:
{job_desc}

Candidate:
- Name: {name}
- Target Role: {role}
- Contact: {contact}

Portfolio Evidence (top matches):
{portfolio_text}

Tone/style preference: {tone}
Length preference: {length_hint}

{email_instructions}
"""),
        ]
    )
    return template.partial(
        job_desc=job_desc.strip(),
        name=name,
        role=role,
        contact=contact,
        portfolio_text=portfolio_text,
        tone=tone,
        length_hint=length_hint,
        email_instructions=EMAIL_INSTRUCTIONS,
    )
