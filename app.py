import ast
import json
import math
import os
import re
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import Any

from flask import Flask, jsonify, render_template_string, request

app = Flask(__name__)

NOTES_FILE = Path("/tmp/echo_ai_notes.json") if os.getenv("VERCEL") else Path("agent_notes.json")
MAX_AGENT_STEPS = 8
DEFAULT_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")
IMAGE_MODEL = os.getenv("GEMINI_IMAGE_MODEL", "gemini-2.5-flash-image")

SYSTEM_INSTRUCTION = """You are Echo AI, a helpful, resourceful AI Agent.
You have access to tools:
- calculate: evaluate math expressions accurately.
- get_current_time: get the current local date and time.
- save_note: save a persistent note.
- read_notes: search or list saved notes.
- fetch_webpage: fetch and read text from a public URL.
- generate_image: generate an image from a text prompt when the user asks for a picture, illustration, or art.

Formatting rules:
- For math powers, superscripts, subscripts, and formulas, use LaTeX ($x^2$, $H_2O$, $\\frac{a}{b}$, $$E = mc^2$$) so the web UI renders them cleanly.
- When you generate an image with generate_image, briefly describe what you created—the UI displays the image automatically."""

TOOL_DECLARATIONS = [
    {
        "functionDeclarations": [
            {
                "name": "calculate",
                "description": "Evaluate a mathematical expression accurately (e.g. '5000 * (1 + 0.07)**10').",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "expression": {"type": "STRING", "description": "Math expression to evaluate"}
                    },
                    "required": ["expression"],
                },
            },
            {
                "name": "get_current_time",
                "description": "Return the current date, weekday, and time.",
                "parameters": {"type": "OBJECT", "properties": {}},
            },
            {
                "name": "save_note",
                "description": "Save a note with a title and content.",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "title": {"type": "STRING", "description": "Note title"},
                        "content": {"type": "STRING", "description": "Note content"},
                    },
                    "required": ["title", "content"],
                },
            },
            {
                "name": "read_notes",
                "description": "Read saved notes, optionally filtering by a keyword query.",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "query": {"type": "STRING", "description": "Optional keyword filter"}
                    },
                },
            },
            {
                "name": "fetch_webpage",
                "description": "Fetch and return a plain-text excerpt from a public http/https URL.",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "url": {"type": "STRING", "description": "Public http/https URL"}
                    },
                    "required": ["url"],
                },
            },
            {
                "name": "generate_image",
                "description": "Generate an image from a descriptive text prompt.",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "prompt": {"type": "STRING", "description": "Visual prompt for the image"}
                    },
                    "required": ["prompt"],
                },
            },
        ]
    }
]


# ---------------------------------------------------------------------------
# Agent Tools
# ---------------------------------------------------------------------------

_SAFE_MATH_NAMES = {
    "abs": abs,
    "round": round,
    "min": min,
    "max": max,
    "pow": pow,
    "sqrt": math.sqrt,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "log": math.log,
    "log10": math.log10,
    "exp": math.exp,
    "pi": math.pi,
    "e": math.e,
}

_SAFE_BIN_OPS = {
    ast.Add: lambda a, b: a + b,
    ast.Sub: lambda a, b: a - b,
    ast.Mult: lambda a, b: a * b,
    ast.Div: lambda a, b: a / b,
    ast.FloorDiv: lambda a, b: a // b,
    ast.Mod: lambda a, b: a % b,
    ast.Pow: lambda a, b: a**b,
}

_SAFE_UNARY_OPS = {
    ast.UAdd: lambda a: +a,
    ast.USub: lambda a: -a,
}


def _eval_ast(node: ast.AST) -> Any:
    if isinstance(node, ast.Expression):
        return _eval_ast(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.Name) and node.id in _SAFE_MATH_NAMES:
        return _SAFE_MATH_NAMES[node.id]
    if isinstance(node, ast.BinOp) and type(node.op) in _SAFE_BIN_OPS:
        return _SAFE_BIN_OPS[type(node.op)](_eval_ast(node.left), _eval_ast(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _SAFE_UNARY_OPS:
        return _SAFE_UNARY_OPS[type(node.op)](_eval_ast(node.operand))
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        fn = _SAFE_MATH_NAMES.get(node.func.id)
        if callable(fn):
            args = [_eval_ast(arg) for arg in node.args]
            return fn(*args)
    raise ValueError("Unsupported expression")


def calculate(expression: str) -> str:
    try:
        tree = ast.parse(str(expression).strip(), mode="eval")
        return str(_eval_ast(tree))
    except Exception as exc:
        return f"Error evaluating '{expression}': {exc}"


def get_current_time() -> str:
    return datetime.now().strftime("%A, %B %d, %Y at %I:%M:%S %p")


def _load_notes() -> list[dict[str, str]]:
    if not NOTES_FILE.exists():
        return []
    try:
        return json.loads(NOTES_FILE.read_text(encoding="utf-8"))
    except Exception:
        return []


def save_note(title: str, content: str) -> str:
    notes = _load_notes()
    notes.append(
        {
            "title": str(title).strip(),
            "content": str(content).strip(),
            "saved_at": datetime.now().isoformat(timespec="seconds"),
        }
    )
    NOTES_FILE.write_text(json.dumps(notes, indent=2), encoding="utf-8")
    return f"Saved note '{title}' (total notes: {len(notes)})."


def read_notes(query: str = "") -> str:
    notes = _load_notes()
    if not notes:
        return "No notes saved yet."
    q = str(query).strip().lower()
    matched = [
        n for n in notes if not q or q in n["title"].lower() or q in n["content"].lower()
    ]
    return json.dumps(matched, indent=2) if matched else f"No notes matched '{query}'."


def fetch_webpage(url: str) -> str:
    if not str(url).startswith(("http://", "https://")):
        return "Error: URL must start with http:// or https://"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "EchoAI/1.0"})
        with urllib.request.urlopen(req, timeout=8) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
        cleaned = re.sub(r"<(script|style)[^>]*>.*?</\1>", " ", raw, flags=re.S | re.I)
        cleaned = re.sub(r"<[^>]+>", " ", cleaned)
        cleaned = re.sub(r"\s+", " ", cleaned).strip()
        return cleaned[:2500] if cleaned else "Page returned no readable text."
    except Exception as exc:
        return f"Error fetching '{url}': {exc}"


def _gemini_post(model: str, payload: dict[str, Any], api_key: str) -> dict[str, Any]:
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{urllib.parse.quote(model)}:generateContent?key={urllib.parse.quote(api_key)}"
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=25) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        try:
            err_msg = json.loads(body).get("error", {}).get("message", body)
        except Exception:
            err_msg = body
        raise RuntimeError(f"Gemini API HTTP {exc.code}: {err_msg}") from exc


def generate_image(prompt: str) -> str:
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        return "Error: GEMINI_API_KEY is not configured on the server."
    try:
        data = _gemini_post(
            IMAGE_MODEL,
            {
                "contents": [{"role": "user", "parts": [{"text": str(prompt)}]}],
                "generationConfig": {"responseModalities": ["TEXT", "IMAGE"]},
            },
            api_key,
        )
        parts = data.get("candidates", [{}])[0].get("content", {}).get("parts", [])
        for part in parts:
            inline = part.get("inlineData")
            if inline and inline.get("data"):
                mime = inline.get("mimeType") or "image/png"
                return f"DATA_URI:data:{mime};base64,{inline['data']}"
        return "No image was returned by the model."
    except Exception as exc:
        return f"Image generation error (note: image models require a paid Gemini API tier): {exc}"


TOOL_MAP = {
    "calculate": calculate,
    "get_current_time": get_current_time,
    "save_note": save_note,
    "read_notes": read_notes,
    "fetch_webpage": fetch_webpage,
    "generate_image": generate_image,
}


# ---------------------------------------------------------------------------
# Stateless Agent Loop (Zero heavy SDKs, Vercel-safe)
# ---------------------------------------------------------------------------

def run_agent_turn(
    user_message: str,
    client_history: list[dict[str, str]],
    model_name: str,
) -> dict[str, Any]:
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError(
            "GEMINI_API_KEY is not set on the server. Add it in Vercel Project Settings -> Environment Variables."
        )

    contents: list[dict[str, Any]] = []
    for item in client_history[-20:]:
        role = "model" if item.get("role") == "model" else "user"
        text = str(item.get("text") or "")
        if text:
            contents.append({"role": role, "parts": [{"text": text}]})

    contents.append({"role": "user", "parts": [{"text": user_message}]})

    trace: list[dict[str, Any]] = []
    images: list[str] = []
    active_model = model_name or DEFAULT_MODEL

    for step in range(1, MAX_AGENT_STEPS + 1):
        data = _gemini_post(
            active_model,
            {
                "systemInstruction": {"parts": [{"text": SYSTEM_INSTRUCTION}]},
                "contents": contents,
                "tools": TOOL_DECLARATIONS,
                "generationConfig": {"temperature": 0.3},
            },
            api_key,
        )

        candidate = (data.get("candidates") or [{}])[0]
        candidate_content = candidate.get("content")
        if not candidate_content:
            raise RuntimeError("Empty response from Gemini.")

        contents.append(candidate_content)
        parts = candidate_content.get("parts") or []
        fn_calls = [p["functionCall"] for p in parts if "functionCall" in p]

        if not fn_calls:
            final_text = "".join(p.get("text", "") for p in parts) or "(No response text returned.)"
            return {
                "reply": final_text,
                "trace": trace,
                "images": images,
                "steps": step,
            }

        fn_responses: list[dict[str, Any]] = []
        for fc in fn_calls:
            tool_name = fc.get("name", "")
            tool_args = fc.get("args") or {}
            fn = TOOL_MAP.get(tool_name)

            if fn is None:
                tool_result = f"Error: unknown tool '{tool_name}'"
            else:
                try:
                    tool_result = str(fn(**tool_args))
                except Exception as exc:
                    tool_result = f"Tool execution error: {exc}"

            if tool_result.startswith("DATA_URI:"):
                data_uri = tool_result.split("DATA_URI:", 1)[1].strip()
                images.append(data_uri)
                logged_result = "[Generated PNG Image]"
                model_result = "Image generated successfully and displayed to the user."
            else:
                logged_result = tool_result
                model_result = tool_result

            trace.append(
                {
                    "step": step,
                    "tool": tool_name,
                    "args": tool_args,
                    "result": logged_result,
                }
            )
            fn_responses.append(
                {
                    "functionResponse": {
                        "name": tool_name,
                        "response": {"result": model_result},
                    }
                }
            )

        contents.append({"role": "user", "parts": fn_responses})

    return {
        "reply": "I reached the maximum number of reasoning steps for this turn.",
        "trace": trace,
        "images": images,
        "steps": MAX_AGENT_STEPS,
    }


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Echo AI</title>
  <link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.css" />
  <script src="https://cdn.jsdelivr.net/npm/marked@12.0.2/marked.min.js"></script>
  <script src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.js"></script>
  <script src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/contrib/auto-render.min.js"></script>
  <style>
    :root {
      --bg: #f4f7fb;
      --surface: #ffffff;
      --surface-2: #eef2f7;
      --border: #d8e0ea;
      --text: #1b2430;
      --muted: #5c6b7f;
      --accent: #2563eb;
      --accent-hover: #1d4ed8;
      --accent-soft: rgba(37, 99, 235, 0.1);
      --red: #dc2626;
      --shadow: 0 4px 16px rgba(15, 23, 42, 0.06);
    }
    * { box-sizing: border-box; margin: 0; padding: 0; }
    body {
      font-family: "Inter", -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: var(--bg);
      color: var(--text);
      height: 100vh;
      display: flex;
      flex-direction: column;
      overflow: hidden;
    }
    header {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
      padding: 12px 20px;
      background: var(--surface);
      border-bottom: 1px solid var(--border);
      box-shadow: 0 1px 4px rgba(15, 23, 42, 0.04);
      flex-wrap: wrap;
    }
    .brand { display: flex; align-items: center; gap: 10px; font-weight: 700; font-size: 16px; }
    .logo-dot { width: 10px; height: 10px; border-radius: 50%; background: linear-gradient(135deg, #2563eb, #06b6d4); }
    .badge {
      font-size: 12px; padding: 4px 10px; border-radius: 999px;
      background: var(--accent-soft); color: var(--accent); font-weight: 600;
      border: none; cursor: pointer; outline: none;
    }
    button.secondary {
      background: var(--surface); color: var(--text); border: 1px solid var(--border);
      padding: 6px 13px; border-radius: 8px; cursor: pointer; font-size: 13px; font-weight: 500;
    }
    button.secondary:hover { border-color: var(--accent); background: var(--surface-2); }
    .workspace { flex: 1; display: grid; grid-template-columns: 1fr 340px; min-height: 0; }
    .chat-pane { display: flex; flex-direction: column; min-height: 0; border-right: 1px solid var(--border); }
    .messages { flex: 1; overflow-y: auto; padding: 20px; display: flex; flex-direction: column; gap: 14px; }
    @keyframes popIn {
      from { opacity: 0; transform: translateY(10px) scale(0.985); }
      to { opacity: 1; transform: translateY(0) scale(1); }
    }
    .msg {
      max-width: 80%; padding: 13px 16px; border-radius: 14px; line-height: 1.58;
      font-size: 14.5px; word-break: break-word;
      animation: popIn 0.24s cubic-bezier(0.22, 1, 0.36, 1) forwards;
    }
    .msg.user {
      align-self: flex-end; background: var(--accent); color: #ffffff;
      border-bottom-right-radius: 4px; box-shadow: 0 3px 10px rgba(37, 99, 235, 0.22); white-space: pre-wrap;
    }
    .msg.agent {
      align-self: flex-start; background: var(--surface); border: 1px solid var(--border);
      border-bottom-left-radius: 4px; box-shadow: var(--shadow);
    }
    .msg.agent p { margin-bottom: 8px; }
    .msg.agent p:last-child { margin-bottom: 0; }
    .msg.agent ul, .msg.agent ol { margin: 6px 0 8px 20px; }
    .msg.agent code { background: var(--surface-2); padding: 2px 5px; border-radius: 5px; font-family: ui-monospace, monospace; font-size: 13px; }
    .msg.agent pre { background: #1e293b; color: #f8fafc; padding: 12px; border-radius: 8px; overflow-x: auto; margin: 8px 0; }
    .msg.agent pre code { background: transparent; padding: 0; color: inherit; }
    .msg.error { align-self: flex-start; background: #fef2f2; border: 1px solid #fecaca; color: var(--red); }
    .generated-img { display: block; max-width: 100%; width: 340px; height: auto; border-radius: 10px; margin-top: 10px; border: 1px solid var(--border); }
    .thinking-bubble { display: inline-flex; align-items: center; gap: 8px; color: var(--muted); font-size: 13.5px; font-weight: 500; }
    .typing-dots { display: inline-flex; gap: 4px; }
    .typing-dots span { width: 7px; height: 7px; border-radius: 50%; background: var(--accent); animation: bounceDot 1.2s infinite ease-in-out; }
    .typing-dots span:nth-child(2) { animation-delay: 0.18s; }
    .typing-dots span:nth-child(3) { animation-delay: 0.36s; }
    @keyframes bounceDot { 0%, 80%, 100% { transform: scale(0.6); opacity: 0.4; } 40% { transform: scale(1.1); opacity: 1; } }
    .quick-prompts { display: flex; flex-wrap: wrap; gap: 8px; padding: 0 20px 12px; }
    .chip { font-size: 12.5px; padding: 6px 12px; border-radius: 999px; background: var(--surface); border: 1px solid var(--border); color: var(--muted); cursor: pointer; }
    .chip:hover { color: var(--accent); border-color: var(--accent); background: var(--accent-soft); }
    .composer { display: flex; gap: 10px; padding: 14px 20px; background: var(--surface); border-top: 1px solid var(--border); }
    .composer input { flex: 1; background: var(--bg); border: 1px solid var(--border); border-radius: 10px; padding: 11px 14px; color: var(--text); font-size: 14px; outline: none; min-width: 0; }
    .composer input:focus { border-color: var(--accent); background: var(--surface); }
    .composer button { background: var(--accent); color: #ffffff; border: none; border-radius: 10px; padding: 0 20px; font-weight: 600; cursor: pointer; }
    .composer button:hover { background: var(--accent-hover); }
    .composer button:disabled { opacity: 0.5; cursor: not-allowed; }
    .trace-pane { display: flex; flex-direction: column; background: var(--surface); min-height: 0; }
    .trace-header { padding: 14px 16px; border-bottom: 1px solid var(--border); font-size: 12px; font-weight: 700; color: var(--muted); text-transform: uppercase; letter-spacing: 0.05em; }
    .trace-list { flex: 1; overflow-y: auto; padding: 14px; display: flex; flex-direction: column; gap: 10px; }
    .trace-card { background: var(--bg); border: 1px solid var(--border); border-radius: 10px; padding: 10px 12px; font-size: 12px; animation: popIn 0.25s ease forwards; }
    .trace-card .step-title { color: var(--accent); font-weight: 600; margin-bottom: 6px; }
    .trace-card pre { background: var(--surface); border: 1px solid var(--border); padding: 8px; border-radius: 6px; overflow-x: auto; color: var(--text); margin-top: 4px; font-family: ui-monospace, monospace; font-size: 11px; }
    .empty-trace { color: var(--muted); font-size: 13px; line-height: 1.5; }
    @media (max-width: 860px) { .workspace { grid-template-columns: 1fr; } .trace-pane { display: none; } }
  </style>
</head>
<body>
  <header>
    <div class="brand">
      <span class="logo-dot"></span>
      <span>Echo AI</span>
      <select id="modelSelect" class="badge">
        <option value="gemini-3.8-flash" selected>gemini-3.8-flash</option>
        <option value="gemini-3.6-flash">gemini-3.6-flash</option>
        <option value="gemini-3.5-flash-lite">gemini-3.5-flash-lite</option>
        <option value="gemini-2.5-flash-lite">gemini-2.5-flash-lite</option>
      </select>
    </div>
    <button id="resetBtn" class="secondary" type="button">New Session</button>
  </header>

  <main class="workspace">
    <section class="chat-pane">
      <div id="messages" class="messages">
        <div class="msg agent">Hello! I'm <strong>Echo AI</strong>. I can render math like <i>x</i><sup>2</sup> + <i>y</i><sup>2</sup> = <i>r</i><sup>2</sup> and H<sub>2</sub>O, run calculations, save notes, fetch webpages, and generate images—with zero API setup needed on your end.</div>
      </div>
      <div class="quick-prompts">
        <button class="chip" type="button" data-prompt="Write the quadratic formula and explain x^2 + H_2O formatting.">Math &amp; subscripts</button>
        <button class="chip" type="button" data-prompt="Generate an image of a cozy futuristic desk with a glowing AI hologram.">Generate image</button>
        <button class="chip" type="button" data-prompt="Calculate 5000 * (1 + 0.07)**10 and tell me the profit.">Compound interest</button>
        <button class="chip" type="button" data-prompt="What time is it right now?">Current time</button>
      </div>
      <form id="chatForm" class="composer">
        <input id="promptInput" type="text" placeholder="Ask Echo AI to do something..." autocomplete="off" />
        <button id="sendBtn" type="submit">Send</button>
      </form>
    </section>
    <aside class="trace-pane">
      <div class="trace-header">Live Agent Tool Trace</div>
      <div id="traceList" class="trace-list">
        <div class="empty-trace">Tool calls, arguments, and results from Echo AI's agent loop will appear here in real time.</div>
      </div>
    </aside>
  </main>

  <script>
    let chatHistory = [];
    const messagesEl = document.getElementById("messages");
    const traceListEl = document.getElementById("traceList");
    const promptInput = document.getElementById("promptInput");
    const sendBtn = document.getElementById("sendBtn");
    const chatForm = document.getElementById("chatForm");
    const resetBtn = document.getElementById("resetBtn");
    const modelSelect = document.getElementById("modelSelect");

    function formatMarkdownAndMath(el, text) {
      if (typeof marked !== "undefined") { el.innerHTML = marked.parse(text); }
      else { el.textContent = text; }
      if (typeof renderMathInElement === "function") {
        renderMathInElement(el, {
          delimiters: [{ left: "$$", right: "$$", display: true }, { left: "$", right: "$", display: false }],
          throwOnError: false
        });
      }
    }

    function appendUserMessage(text) {
      const div = document.createElement("div");
      div.className = "msg user";
      div.textContent = text;
      messagesEl.appendChild(div);
      messagesEl.scrollTop = messagesEl.scrollHeight;
    }

    function appendThinkingBubble() {
      const div = document.createElement("div");
      div.className = "msg agent";
      div.innerHTML = `<div class="thinking-bubble"><div class="typing-dots"><span></span><span></span><span></span></div><span>Echo AI is thinking...</span></div>`;
      messagesEl.appendChild(div);
      messagesEl.scrollTop = messagesEl.scrollHeight;
      return div;
    }

    function animateAgentReply(fullText, images) {
      const div = document.createElement("div");
      div.className = "msg agent";
      messagesEl.appendChild(div);
      const words = fullText.split(/(\s+)/);
      let idx = 0, current = "";
      const stepSize = Math.max(1, Math.ceil(words.length / 45));
      return new Promise((resolve) => {
        const timer = setInterval(() => {
          for (let i = 0; i < stepSize && idx < words.length; i++) current += words[idx++];
          formatMarkdownAndMath(div, current);
          messagesEl.scrollTop = messagesEl.scrollHeight;
          if (idx >= words.length) {
            clearInterval(timer);
            if (Array.isArray(images)) {
              for (const src of images) {
                const img = document.createElement("img");
                img.src = src; img.alt = "Generated by Echo AI"; img.className = "generated-img";
                div.appendChild(img);
              }
            }
            messagesEl.scrollTop = messagesEl.scrollHeight;
            resolve();
          }
        }, 28);
      });
    }

    function escapeHtml(str) {
      return String(str).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
    }

    function renderTrace(trace) {
      if (!trace || trace.length === 0) {
        traceListEl.innerHTML = '<div class="empty-trace">No tools were needed for the last response.</div>';
        return;
      }
      traceListEl.innerHTML = "";
      for (const item of trace) {
        const card = document.createElement("div");
        card.className = "trace-card";
        card.innerHTML = `<div class="step-title">Step ${item.step} · ${escapeHtml(item.tool)}()</div><div>Args:</div><pre>${escapeHtml(JSON.stringify(item.args, null, 2))}</pre><div style="margin-top:6px;">Result:</div><pre>${escapeHtml(item.result)}</pre>`;
        traceListEl.appendChild(card);
      }
    }

    chatForm.addEventListener("submit", async (e) => {
      e.preventDefault();
      const text = promptInput.value.trim();
      if (!text) return;
      appendUserMessage(text);
      promptInput.value = "";
      sendBtn.disabled = true;
      const thinkingEl = appendThinkingBubble();
      try {
        const res = await fetch("/api/chat", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ message: text, history: chatHistory, model: modelSelect.value })
        });
        const data = await res.json();
        thinkingEl.remove();
        if (!res.ok) {
          const errDiv = document.createElement("div");
          errDiv.className = "msg error";
          errDiv.textContent = "Error: " + (data.error || "Request failed");
          messagesEl.appendChild(errDiv);
        } else {
          chatHistory.push({ role: "user", text });
          chatHistory.push({ role: "model", text: data.reply });
          renderTrace(data.trace);
          await animateAgentReply(data.reply, data.images || []);
        }
      } catch (err) {
        thinkingEl.remove();
        const errDiv = document.createElement("div");
        errDiv.className = "msg error";
        errDiv.textContent = "Network error: " + err.message;
        messagesEl.appendChild(errDiv);
      } finally {
        sendBtn.disabled = false;
        promptInput.focus();
      }
    });

    resetBtn.addEventListener("click", () => {
      chatHistory = [];
      messagesEl.innerHTML = '<div class="msg agent">Session reset. Ready for a new task!</div>';
      traceListEl.innerHTML = '<div class="empty-trace">Tool calls, arguments, and results from Echo AI\'s agent loop will appear here in real time.</div>';
    });

    document.querySelectorAll(".chip").forEach((chip) => {
      chip.addEventListener("click", () => {
        promptInput.value = chip.dataset.prompt || "";
        promptInput.focus();
      });
    });
  </script>
</body>
</html>"""


@app.route("/")
def index():
    return render_template_string(HTML_PAGE)


@app.route("/api/chat", methods=["POST"])
def chat():
    data = request.get_json(silent=True) or {}
    message = (data.get("message") or "").strip()
    history = data.get("history") or []
    model_name = (data.get("model") or DEFAULT_MODEL).strip()

    if not message:
        return jsonify({"error": "Message cannot be empty."}), 400

    try:
        result = run_agent_turn(message, history, model_name)
        return jsonify(result)
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)
