"""
jarvis_apps.py - Updated System App Indexer, Direct YouTube Auto-Play, Calculator & Skydive OS Controls.

Includes:
  * Relaxed app matching (0.55 fuzzy threshold + filler stripping + apps.json support)
  * Direct YouTube video playback (opens the first matching video URL directly instead of search results)
  * Safe offline calculator, Skydive OS controls, and multi-step command planner
"""
from __future__ import annotations

import ast
import difflib
import json
import operator
import os
import platform
import re
import shutil
import subprocess
import sys
import time
import urllib.parse
import urllib.request
import webbrowser
from dataclasses import dataclass, field

import psutil

HERE = os.path.dirname(os.path.abspath(__file__))
WIN = sys.platform.startswith("win")
MAC = sys.platform == "darwin"

BROWSERS = {
    "chrome": "chrome",
    "google chrome": "chrome",
    "edge": "msedge",
    "microsoft edge": "msedge",
    "firefox": "firefox",
    "brave": "brave",
    "opera": "opera",
}

SITES = {
    "youtube": "https://www.youtube.com",
    "google": "https://www.google.com",
    "gmail": "https://mail.google.com",
    "github": "https://github.com",
    "chatgpt": "https://chatgpt.com",
    "whatsapp web": "https://web.whatsapp.com",
    "instagram": "https://www.instagram.com",
    "linkedin": "https://www.linkedin.com",
    "spotify web": "https://open.spotify.com",
    "wikipedia": "https://www.wikipedia.org",
}

ALIASES = {
    "vs code": "visual studio code",
    "vscode": "visual studio code",
    "code": "visual studio code",
    "calc": "calculator",
    "node pad": "notepad",
    "note pad": "notepad",
    "crome": "chrome",
    "chrome browser": "chrome",
    "word": "word",
    "ms word": "word",
    "excel": "excel",
    "powerpoint": "powerpoint",
    "ppt": "powerpoint",
    "files": "file explorer",
    "file manager": "file explorer",
    "cmd": "command prompt",
    "terminal": "windows terminal",
    "settings": "settings",
    "task manager": "task manager",
    "whatsapp": "whatsapp",
}

FALLBACK = {
    "notepad": "notepad.exe",
    "calculator": "calc.exe",
    "paint": "mspaint.exe",
    "command prompt": "cmd.exe",
    "cmd": "cmd.exe",
    "powershell": "powershell.exe",
    "file explorer": "explorer.exe",
    "explorer": "explorer.exe",
    "task manager": "taskmgr.exe",
    "snipping tool": "snippingtool.exe",
    "settings": "ms-settings:",
    "chrome": "chrome",
    "edge": "msedge",
    "word": "winword",
    "excel": "excel",
    "powerpoint": "powerpnt",
}


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s.+\-]", " ", text.lower())).strip()


def canon_browser(name: str) -> str | None:
    return BROWSERS.get(_norm(name))


def resolve_site(name: str) -> tuple[str | None, str | None]:
    q = _norm(name)
    if q in SITES:
        return q, SITES[q]
    if re.match(r"^(?:https?://)?[a-z0-9\-]+\.[a-z]{2,}(?:/.*)?$", q):
        url = q if q.startswith("http") else f"https://{q}"
        return q, url
    return None, None


def launch(kind: str, value: str) -> None:
    if WIN:
        if kind == "appid":
            subprocess.Popen(["explorer.exe", f"shell:AppsFolder\\{value}"])
        elif kind == "cmd":
            subprocess.Popen(["cmd", "/c", "start", "", value])
        else:
            os.startfile(value)
    elif MAC:
        subprocess.Popen(["open", "-a", value] if kind == "mac" else ["open", value])
    else:
        parts = value.split()
        exe = shutil.which(parts[0])
        if not exe:
            raise FileNotFoundError(value)
        subprocess.Popen(
            [exe, *parts[1:]],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )


class AppIndex:
    def __init__(self) -> None:
        self.apps: dict[str, tuple[str, str]] = {}
        self.ready = False

    def build(self) -> int:
        found: dict[str, tuple[str, str]] = {}
        if WIN:
            try:
                out = subprocess.run(
                    ["powershell", "-NoProfile", "-Command", "Get-StartApps | ConvertTo-Json -Compress"],
                    capture_output=True,
                    text=True,
                    timeout=25,
                    creationflags=0x08000000,
                ).stdout
                if out.strip():
                    data = json.loads(out)
                    items = data if isinstance(data, list) else [data]
                    for item in items:
                        name = str(item.get("Name") or "").strip()
                        appid = str(item.get("AppID") or "").strip()
                        if name and appid:
                            found[name] = ("appid", appid)
            except Exception:
                pass

        # Load optional custom apps.json overrides in the same folder
        custom_path = os.path.join(HERE, "apps.json")
        if os.path.isfile(custom_path):
            try:
                with open(custom_path, encoding="utf-8") as f:
                    custom = json.load(f)
                if isinstance(custom, dict):
                    for k, v in custom.items():
                        found[str(k).strip()] = ("path", str(v).strip())
            except Exception:
                pass

        self.apps = found
        self.ready = True
        return len(self.apps)

    def search(self, query: str, limit: int = 3) -> list[tuple[str, float]]:
        q = _norm(query)
        scored: list[tuple[str, float]] = []
        for name in self.apps:
            nl = _norm(name)
            if nl == q:
                score = 1.0
            elif q in nl.split():
                score = 0.92
            elif nl.startswith(q) or q in nl:
                score = 0.82
            else:
                score = difflib.SequenceMatcher(None, q, nl).ratio()
            scored.append((name, score))
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:limit]

    def resolve(self, name: str) -> tuple[str | None, tuple[str, str] | None, float]:
        if not self.ready:
            self.build()
        q = _norm(name)
        q = re.sub(r"^(?:the|my|a)\s+", "", q)
        q = re.sub(r"\s+(?:app|application|program|software|please|now|for me)$", "", q).strip()
        q = ALIASES.get(q, q)
        if not q:
            return None, None, 0.0

        # 1) Exact or word match
        for k, v in self.apps.items():
            kl = _norm(k)
            if kl == q or q in kl.split():
                return k, v, 1.0

        # 2) Relaxed fuzzy match (0.55)
        hits = self.search(q, 1)
        if hits and hits[0][1] >= 0.55:
            return hits[0][0], self.apps[hits[0][0]], hits[0][1]

        # 3) Built-in Windows fallback + PATH executable fallback
        if WIN and q in FALLBACK:
            return q, ("cmd", FALLBACK[q]), 0.8
        exe = shutil.which(q) or shutil.which(q + ".exe")
        if exe:
            return q, ("path", exe), 0.8
        return None, None, 0.0


INDEX = AppIndex()


# ---------------------------------------------------------------- Tool Functions
def tool_open_app(name: str) -> dict:
    matched, target, _ = INDEX.resolve(name)
    if not matched or not target:
        return {"ok": False, "error": f"Could not find an app named '{name}'"}
    try:
        launch(target[0], target[1])
        return {"ok": True, "opened": matched}
    except Exception as exc:
        return {"ok": False, "error": str(exc)[:120]}


def tool_open_url(url: str) -> dict:
    if not re.match(r"^https?://", url):
        url = "https://" + url
    webbrowser.open(url)
    return {"ok": True, "url": url}


def tool_browse(site: str) -> dict:
    label, url = resolve_site(site)
    if not url:
        return tool_search_web(site)
    webbrowser.open(url)
    return {"ok": True, "opened": label or site, "url": url}


def tool_search_web(query: str) -> dict:
    q = (query or "").strip()
    url = "https://www.google.com/search?q=" + urllib.parse.quote_plus(q)
    webbrowser.open(url)
    return {"ok": True, "query": q, "url": url}


def tool_play_youtube(query: str) -> dict:
    """Fetch the first matching YouTube video ID and open it directly so it plays immediately."""
    q = (query or "").strip()
    if not q:
        webbrowser.open("https://www.youtube.com")
        return {"ok": True, "opened": "YouTube"}

    search_url = "https://www.youtube.com/results?search_query=" + urllib.parse.quote_plus(q)
    try:
        req = urllib.request.Request(
            search_url,
            headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"},
        )
        html = urllib.request.urlopen(req, timeout=5).read().decode("utf-8", errors="ignore")
        m = re.search(r'"videoId":"([a-zA-Z0-9_-]{11})"', html)
        if m:
            video_url = f"https://www.youtube.com/watch?v={m.group(1)}"
            webbrowser.open(video_url)
            return {"ok": True, "opened": f"Playing {q} on YouTube", "url": video_url}
    except Exception:
        pass

    webbrowser.open(search_url)
    return {"ok": True, "opened": f"YouTube search for {q}", "url": search_url}


_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.Mod: operator.mod,
    ast.USub: operator.neg,
}


def _safe_eval(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_safe_eval(node.left), _safe_eval(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_safe_eval(node.operand))
    raise ValueError("Unsupported expression")


def tool_calc(expression: str) -> dict:
    expr = expression.lower().strip()
    expr = expr.replace("x", "*").replace("times", "*").replace("plus", "+").replace("minus", "-")
    expr = expr.replace("divided by", "/").replace("divide by", "/").replace("into", "*")
    expr = re.sub(r"[^0-9.+\-*/()%\s]", "", expr).strip()
    if not expr:
        return {"ok": False, "error": "No valid math expression found"}
    try:
        val = _safe_eval(ast.parse(expr, mode="eval").body)
        if isinstance(val, float) and val.is_integer():
            val = int(val)
        else:
            val = round(val, 4) if isinstance(val, float) else val
        return {"ok": True, "expression": expr, "result": val}
    except Exception as exc:
        return {"ok": False, "error": str(exc)[:80]}


def tool_status() -> dict:
    cpu = int(psutil.cpu_percent(interval=0.1))
    ram = int(psutil.virtual_memory().percent)
    bat = psutil.sensors_battery()
    bat_str = f", battery {round(bat.percent)} percent" if bat else ""
    return {"ok": True, "summary": f"CPU is at {cpu} percent, RAM at {ram} percent{bat_str}"}


def tool_skydive(action: str) -> dict:
    import pyautogui
    pyautogui.PAUSE = 0.02
    act = action.lower().strip()
    if act == "snap_left":
        pyautogui.hotkey("win", "left")
        return {"ok": True, "done": "Snapped window left"}
    if act == "snap_right":
        pyautogui.hotkey("win", "right")
        return {"ok": True, "done": "Snapped window right"}
    if act == "play_pause":
        pyautogui.press("playpause")
        return {"ok": True, "done": "Toggled media playback"}
    if act == "next_track":
        pyautogui.press("nexttrack")
        return {"ok": True, "done": "Skipped to next track"}
    if act == "screenshot":
        pyautogui.hotkey("win", "shift", "s")
        return {"ok": True, "done": "Opened screenshot tool"}
    if act == "desktop":
        pyautogui.hotkey("win", "d")
        return {"ok": True, "done": "Showing desktop"}
    if act == "coding_mode":
        tool_open_app("visual studio code")
        return {"ok": True, "done": "Activated coding mode"}
    if act == "read_clip":
        try:
            import tkinter as tk
            r = tk.Tk()
            r.withdraw()
            clip = r.clipboard_get().strip()
            r.destroy()
            return {"ok": True, "done": f"Clipboard says: {clip[:220]}" if clip else "Clipboard is empty"}
        except Exception:
            return {"ok": True, "done": "Clipboard is empty"}
    return {"ok": False, "error": f"Unknown OS control '{action}'"}


TOOL_FUNCS = {
    "open_app": tool_open_app,
    "open_url": tool_open_url,
    "browse": tool_browse,
    "search_web": tool_search_web,
    "play_youtube": tool_play_youtube,
    "calc": tool_calc,
    "status": tool_status,
    "skydive": tool_skydive,
}


def describe(tool_name: str, res: dict) -> str:
    if not res.get("ok"):
        return res.get("error") or f"{tool_name} failed"
    if tool_name == "open_app":
        return f"Opened {res['opened']}"
    if tool_name == "play_youtube":
        return res.get("opened") or "Playing on YouTube"
    if tool_name == "browse":
        return f"Opened {res.get('opened', 'website')}"
    if tool_name == "search_web":
        return f"Searching Google for {res.get('query', '')}"
    if tool_name == "open_url":
        return f"Opened {res.get('url', 'link')}"
    if tool_name == "calc":
        return f"The answer is {res['result']}"
    if tool_name == "status":
        return res["summary"]
    if tool_name == "skydive":
        return res["done"]
    return "Done"


@dataclass
class Plan:
    actions: list[dict] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


def plan_commands(command: str) -> Plan | None:
    raw = command.strip()
    low = re.sub(r"\s+", " ", raw.lower()).strip().rstrip(".!?")
    low = re.sub(r"^(?:hey\s+)?(?:jarvis\s+)?(?:please\s+)?", "", low).strip()

    # Slash commands from dashboard Command Matrix
    if low.startswith("/play "):
        return Plan([{"tool": "play_youtube", "args": {"query": raw[6:].strip()}}])
    if low.startswith("/calc "):
        return Plan([{"tool": "calc", "args": {"expression": raw[6:].strip()}}])
    if low.startswith("/open "):
        return Plan([{"tool": "open_app", "args": {"name": raw[6:].strip()}}])
    if low.startswith("/search "):
        return Plan([{"tool": "search_web", "args": {"query": raw[8:].strip()}}])
    if low in ("/status", "status", "system status", "speak stats"):
        return Plan([{"tool": "status", "args": {}}])

    # Skydive OS controls
    skydive_map = {
        "snap left": "snap_left",
        "snap right": "snap_right",
        "play pause": "play_pause",
        "pause": "play_pause",
        "resume": "play_pause",
        "next track": "next_track",
        "next song": "next_track",
        "screenshot": "screenshot",
        "take screenshot": "screenshot",
        "take a screenshot": "screenshot",
        "read clip": "read_clip",
        "read clipboard": "read_clip",
        "coding mode": "coding_mode",
        "desktop": "desktop",
        "show desktop": "desktop",
    }
    if low in skydive_map:
        return Plan([{"tool": "skydive", "args": {"action": skydive_map[low]}}])

    # YouTube play
    m = re.match(r"^play\s+(.+?)(?:\s+on\s+youtube)?$", low)
    if m and low not in ("play pause",):
        return Plan([{"tool": "play_youtube", "args": {"query": m.group(1).strip()}}])

    # Calculator
    m = re.match(r"^(?:calculate|calc|what is|solve)\s+([0-9.+\-*/()%\s]+|.+?(?:plus|minus|times|divided by|into).+)$", low)
    if m:
        return Plan([{"tool": "calc", "args": {"expression": m.group(1).strip()}}])

    # Web search
    m = re.match(r"^(?:search|google)(?:\s+for)?\s+(.+)$", low)
    if m:
        return Plan([{"tool": "search_web", "args": {"query": m.group(1).strip()}}])

    # Open site or app
    m = re.match(r"^(?:open|launch|start)\s+(.+)$", low)
    if m:
        target = m.group(1).strip()
        _, url = resolve_site(target)
        if url:
            return Plan([{"tool": "browse", "args": {"site": target}}])
        return Plan([{"tool": "open_app", "args": {"name": target}}])

    return None
