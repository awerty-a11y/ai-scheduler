import os
import json
import hashlib
import math

import chromadb
from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
from google import genai


# -------------------------------------------------
# CONFIG
# -------------------------------------------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_FILE = os.path.join(BASE_DIR, "schedule.json")
CHROMA_DIR = os.path.join(BASE_DIR, "chroma")

API_KEY = os.environ.get("GEMINI_API_KEY")

if not API_KEY:
    raise RuntimeError("GEMINI_API_KEY environment variable is missing")

gemini = genai.Client(api_key=API_KEY)

chroma = chromadb.PersistentClient(path=CHROMA_DIR)
collection = chroma.get_or_create_collection(name="schedule")


# -------------------------------------------------
# SIMPLE EMBEDDINGS
# -------------------------------------------------

def make_embedding(text, size=64):
    vector = [0.0] * size

    for word in text.lower().split():
        h = int(hashlib.md5(word.encode()).hexdigest(), 16)
        vector[h % size] += 1.0

    length = math.sqrt(sum(x * x for x in vector))

    if length == 0:
        return vector

    return [x / length for x in vector]


# -------------------------------------------------
# DATA
# -------------------------------------------------

def load_events():
    if not os.path.exists(DATA_FILE):
        return []

    with open(DATA_FILE, "r") as f:
        return json.load(f)


def save_events(events):
    with open(DATA_FILE, "w") as f:
        json.dump(events, f, indent=2)


# -------------------------------------------------
# CHROMADB
# -------------------------------------------------

def rebuild_database():
    events = load_events()

    try:
        existing = collection.get()

        if existing["ids"]:
            collection.delete(ids=existing["ids"])
    except Exception:
        pass

    if not events:
        return

    documents = []
    embeddings = []
    ids = []
    metadatas = []

    for event in events:
        text = (
            f"{event['title']} "
            f"{event['type']} "
            f"{event['date']} "
            f"{event['start_time']} "
            f"{event['end_time']}"
        )

        documents.append(text)
        embeddings.append(make_embedding(text))
        ids.append(event["id"])
        metadatas.append(event)

    collection.add(
        ids=ids,
        documents=documents,
        embeddings=embeddings,
        metadatas=metadatas
    )


if collection.count() == 0:
    rebuild_database()


# -------------------------------------------------
# TOOL 1: GET SCHEDULE
# -------------------------------------------------

def get_schedule(query):
    events = load_events()

    if not events:
        return []

    query_lower = query.lower()

    # Exact date matching
    date_matches = [
        e for e in events
        if e["date"].lower() in query_lower
    ]

    if date_matches:
        return date_matches

    # Keyword filtering
    keywords = query_lower.split()

    matches = []

    for event in events:
        text = (
            f"{event['title']} "
            f"{event['type']} "
            f"{event['date']} "
            f"{event['start_time']} "
            f"{event['end_time']}"
        ).lower()

        score = sum(1 for word in keywords if word in text)

        if score > 0:
            matches.append((score, event))

    matches.sort(key=lambda x: x[0], reverse=True)

    if matches:
        return [event for _, event in matches[:5]]

    # RAG/vector retrieval
    try:
        result = collection.query(
            query_embeddings=[make_embedding(query)],
            n_results=min(5, collection.count())
        )

        return result["metadatas"][0]
    except Exception:
        return events[:5]


# -------------------------------------------------
# TOOL 2: UPDATE SCHEDULE
# -------------------------------------------------

def update_schedule(
    action,
    event_id=None,
    title=None,
    event_type="meeting",
    date=None,
    start_time=None,
    end_time=None
):
    events = load_events()

    if action == "add":

        numbers = []

        for event in events:
            try:
                numbers.append(int(event["id"].split("_")[1]))
            except Exception:
                pass

        new_number = max(numbers, default=0) + 1

        new_event = {
            "id": f"event_{new_number:03d}",
            "title": title or "New Event",
            "type": event_type or "meeting",
            "date": date,
            "start_time": start_time or "09:00",
            "end_time": end_time or "10:00"
        }

        events.append(new_event)
        save_events(events)
        rebuild_database()

        return f"Added {new_event['title']} on {new_event['date']} at {new_event['start_time']}."

    for event in events:

        if event["id"] != event_id:
            continue

        if action == "update":

            if title:
                event["title"] = title

            if date:
                event["date"] = date

            if start_time:
                event["start_time"] = start_time

            if end_time:
                event["end_time"] = end_time

            save_events(events)
            rebuild_database()

            return "Schedule entry updated successfully."

        if action == "delete":

            events.remove(event)
            save_events(events)
            rebuild_database()

            return "Schedule entry removed successfully."

    return "The requested event was not found."


# -------------------------------------------------
# AGENT
# -------------------------------------------------

def run_agent(user_query):

    prompt = f"""
You are an intelligent schedule assistant.

The user has two tools:

1. get_schedule
Use it when the user asks about existing schedule information,
meetings, appointments, workshops, tasks, dates, times, or availability.

2. update_schedule
Use it when the user wants to add, change, move, or remove an event.

Convert dates into YYYY-MM-DD.
Convert times into 24-hour HH:MM.

Return ONLY valid JSON.

For retrieving:
{{
  "tool": "get_schedule",
  "query": "the relevant search query"
}}

For adding:
{{
  "tool": "update_schedule",
  "action": "add",
  "title": "event title",
  "event_type": "meeting",
  "date": "YYYY-MM-DD",
  "start_time": "HH:MM",
  "end_time": "HH:MM"
}}

For updating:
{{
  "tool": "update_schedule",
  "action": "update",
  "event_id": "event_001",
  "title": "optional",
  "date": "optional",
  "start_time": "optional",
  "end_time": "optional"
}}

For deleting:
{{
  "tool": "update_schedule",
  "action": "delete",
  "event_id": "event_001"
}}

User request:
{user_query}
"""

    try:
        response = gemini.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt
        )

        text = response.text.strip()

        if text.startswith("```"):
            text = text.replace("```json", "")
            text = text.replace("```", "")
            text = text.strip()

        decision = json.loads(text)

    except Exception:
        # Basic fallback if Gemini is unavailable
        lower = user_query.lower()

        if any(
            word in lower
            for word in [
                "what",
                "when",
                "schedule",
                "meeting",
                "appointment",
                "workshop",
                "free",
                "busy"
            ]
        ):
            decision = {
                "tool": "get_schedule",
                "query": user_query
            }
        else:
            return "I could not understand the request."

    # -----------------------------
    # TOOL: GET
    # -----------------------------

    if decision.get("tool") == "get_schedule":

        results = get_schedule(
            decision.get("query", user_query)
        )

        if not results:
            return "No matching schedule entries found."

        lines = []

        for event in results:
            lines.append(
                f"• {event['title']} "
                f"({event['type']}) — "
                f"{event['date']} "
                f"{event['start_time']}-{event['end_time']}"
            )

        return "\n".join(lines)

    # -----------------------------
    # TOOL: UPDATE
    # -----------------------------

    if decision.get("tool") == "update_schedule":

        return update_schedule(
            action=decision.get("action"),
            event_id=decision.get("event_id"),
            title=decision.get("title"),
            event_type=decision.get("event_type", "meeting"),
            date=decision.get("date"),
            start_time=decision.get("start_time"),
            end_time=decision.get("end_time")
        )

    return "I could not determine which schedule action to perform."


# -------------------------------------------------
# FASTAPI
# -------------------------------------------------

app = FastAPI(
    title="Agentic RAG Schedule Assistant"
)


class UserQuery(BaseModel):
    query: str


@app.get("/health")
def health():
    return {
        "status": "running",
        "service": "Agentic RAG Schedule Assistant"
    }


@app.get("/", response_class=HTMLResponse)
def home():

    return """
<!DOCTYPE html>
<html>
<head>
    <title>Agentic RAG Schedule Assistant</title>

    <style>
        body {
            font-family: Arial, sans-serif;
            background: #f5f7fb;
            margin: 0;
            padding: 40px;
        }

        .container {
            max-width: 800px;
            margin: auto;
            background: white;
            padding: 30px;
            border-radius: 15px;
            box-shadow: 0 5px 25px rgba(0,0,0,0.1);
        }

        h1 {
            color: #222;
        }

        textarea {
            width: 100%;
            height: 110px;
            padding: 12px;
            font-size: 16px;
            box-sizing: border-box;
            border: 1px solid #ccc;
            border-radius: 8px;
        }

        button {
            margin-top: 12px;
            padding: 12px 25px;
            background: #111827;
            color: white;
            border: none;
            border-radius: 8px;
            cursor: pointer;
            font-size: 16px;
        }

        button:hover {
            background: #374151;
        }

        #answer {
            margin-top: 25px;
            padding: 20px;
            background: #f1f5f9;
            border-radius: 10px;
            white-space: pre-wrap;
            min-height: 30px;
        }
    </style>
</head>

<body>

<div class="container">

    <h1>📅 Agentic RAG Schedule Assistant</h1>

    <p>
        Ask about your schedule or add, update, and remove events.
    </p>

    <textarea
        id="query"
        placeholder="Example: What meetings do I have?"
    ></textarea>

    <br>

    <button onclick="askAssistant()">
        Ask Assistant
    </button>

    <div id="answer">
        Your answer will appear here.
    </div>

</div>

<script>

async function askAssistant() {

    const query =
        document.getElementById("query").value;

    const answer =
        document.getElementById("answer");

    if (!query.trim()) {
        answer.innerText = "Please enter a question.";
        return;
    }

    answer.innerText = "Thinking...";

    try {

        const response = await fetch(
            "/ask",
            {
                method: "POST",
                headers: {
                    "Content-Type": "application/json"
                },
                body: JSON.stringify({
                    query: query
                })
            }
        );

        const data = await response.json();

        answer.innerText =
            data.answer || data.error || "No response.";

    } catch (error) {

        answer.innerText =
            "Error connecting to the assistant.";

    }
}

</script>

</body>
</html>
"""


@app.post("/ask")
def ask(request: UserQuery):

    try:

        answer = run_agent(request.query)

        return {
            "answer": answer
        }

    except Exception as e:

        return {
            "error": str(e)
        }
