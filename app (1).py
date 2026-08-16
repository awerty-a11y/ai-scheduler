import os, json, hashlib, math, re
import chromadb
from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
from google import genai

BASE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(BASE, "schedule.json")

client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
db = chromadb.PersistentClient(path=os.path.join(BASE, "chroma"))
collection = db.get_or_create_collection("schedule")

def embed(text, size=64):
    v = [0.0] * size
    for w in text.lower().split():
        v[int(hashlib.md5(w.encode()).hexdigest(),16) % size] += 1
    n = math.sqrt(sum(x*x for x in v)) or 1
    return [x/n for x in v]

def rebuild():
    data = json.load(open(DATA))
    if collection.count():
        collection.delete(ids=collection.get()["ids"])
    if data:
        collection.add(
            ids=[e["id"] for e in data],
            documents=[f"{e['title']} {e['type']} {e['date']} {e['start_time']} {e['end_time']}" for e in data],
            metadatas=data,
            embeddings=[embed(f"{e['title']} {e['type']} {e['date']} {e['start_time']} {e['end_time']}") for e in data]
        )

if collection.count() == 0:
    rebuild()

# TOOL 1
def get_schedule(query):
    if not collection.count():
        return []
    r = collection.query(
        query_embeddings=[embed(query)],
        n_results=min(5, collection.count())
    )
    return r["metadatas"][0]

# TOOL 2
def update_schedule(action, event_id=None, title=None, event_type="meeting",
                    date=None, start_time=None, end_time="17:00"):
    data = json.load(open(DATA))

    if action == "add":
        nums = [int(e["id"].split("_")[1]) for e in data]
        eid = f"event_{max(nums,default=0)+1:03d}"
        data.append({
            "id":eid, "title":title or "New Event",
            "type":event_type, "date":date,
            "start_time":start_time or "09:00",
            "end_time":end_time
        })
        json.dump(data,open(DATA,"w"),indent=2)
        rebuild()
        return "Event added successfully."

    for e in data:
        if e["id"] == event_id:
            if action == "update":
                if title: e["title"] = title
                if date: e["date"] = date
                if start_time: e["start_time"] = start_time
                if end_time: e["end_time"] = end_time
            elif action == "delete":
                data.remove(e)
            else:
                return "Invalid action."
            json.dump(data,open(DATA,"w"),indent=2)
            rebuild()
            return "Event updated successfully." if action=="update" else "Event deleted successfully."

    return "Event not found."

# AGENT
def agent(query):
    prompt = f"""You are a schedule assistant with two tools:
get_schedule and update_schedule.

Return ONLY JSON.

For questions:
{{"tool":"get_schedule","query":"..."}}

For adding:
{{"tool":"update_schedule","action":"add","title":"...","event_type":"meeting","date":"YYYY-MM-DD","start_time":"HH:MM","end_time":"HH:MM"}}

For updating:
{{"tool":"update_schedule","action":"update","event_id":"...","start_time":"HH:MM"}}

For deleting:
{{"tool":"update_schedule","action":"delete","event_id":"..."}}

User: {query}"""

    r = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt
    )

    action = json.loads(
        r.text.replace("```json","").replace("```","").strip()
    )

    if action["tool"] == "get_schedule":
        results = get_schedule(action["query"])
        if not results:
            return "No matching events found."
        return "\n".join(
            f"• {e['title']} — {e['date']} {e['start_time']}-{e['end_time']}"
            for e in results
        )

    return update_schedule(
        action=action.get("action"),
        event_id=action.get("event_id"),
        title=action.get("title"),
        event_type=action.get("event_type","meeting"),
        date=action.get("date"),
        start_time=action.get("start_time"),
        end_time=action.get("end_time","17:00")
    )

app = FastAPI(title="Agentic RAG Schedule Assistant")

class Query(BaseModel):
    query: str

@app.get("/health")
def health():
    return {"status":"running","service":"Agentic RAG Schedule Assistant"}

@app.get("/",response_class=HTMLResponse)
def home():
    return """<!doctype html>
<html><head><title>Schedule Assistant</title>
<style>
body{font-family:Arial;max-width:800px;margin:50px auto;padding:20px}
textarea{width:100%;height:100px;padding:10px}
button{padding:12px 25px;margin-top:10px;background:#111;color:white;border:0;border-radius:8px}
#answer{margin-top:20px;padding:20px;background:#eee;white-space:pre-wrap}
</style></head>
<body>
<h1>📅 Agentic RAG Schedule Assistant</h1>
<p>Ask about your schedule or update it.</p>
<textarea id="q" placeholder="What meetings do I have?"></textarea>
<br><button onclick="ask()">Ask Assistant</button>
<div id="answer"></div>
<script>
async function ask(){
 let q=document.getElementById("q").value;
 let a=document.getElementById("answer");
 a.innerText="Thinking...";
 let r=await fetch("/ask",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({query:q})});
 let d=await r.json();
 a.innerText=d.answer||d.error;
}
</script></body></html>"""

@app.post("/ask")
def ask(q: Query):
    try:
        return {"answer":agent(q.query)}
    except Exception as e:
        return {"error":str(e)}
"""

print("app.py created")
