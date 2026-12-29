#!/usr/bin/env python3
"""
jarvis_live.py - real-time voice assistant backend on the Gemini Live API.

  mic (16 kHz PCM, 32 ms chunks) --> Live API --> speaker (24 kHz PCM, 20 ms blocks)
                 |                       |
            FFT spectrum            tool calls --> allow-listed OS actions
                 \\______ WebSocket (50 fps) ______/
                                  |
                      browser canvas at http://127.0.0.1:8765

Setup (Python 3.11+):
    uv pip install google-genai sounddevice numpy aiohttp
    $env:GEMINI_API_KEY = "your-new-key"        # this PowerShell window only
Run:
    python jarvis_live.py --list-devices
    python jarvis_live.py                        # opens the dashboard, just start talking
    python jarvis_live.py --mic 1 --speaker 4 --model gemini-3.1-flash-live-preview

Use headphones: with open speakers the mic hears the assistant. The API handles barge-in
(you can interrupt it), but headphones give the cleanest, fastest turn-taking.

Latency design
  * 32 ms mic chunks, streamed as they are captured; the queue drops the oldest audio if it
    ever backs up, so lag cannot accumulate.
  * Server-side voice activity detection tuned for fast end-of-speech (300 ms of silence).
  * Playback uses a small low-latency output stream; on barge-in the buffer is flushed at once.
  * Tool calls run in worker threads, launch apps without waiting for them, and are answered
    before any UI update is sent.
  * The spectrum is computed in the audio callbacks (about 0.1 ms) and pushed at 50 fps.

Security
  * Web server binds to 127.0.0.1 only and checks the Host and Origin headers (blocks DNS rebinding
    and other websites talking to it).
  * The model can call only the four tools below. open_app uses an allow-list (plus your own
    apps.json); no shell strings are ever built from model output. open_url accepts http/https only.
  * Optional apps.json next to this file adds your own apps, e.g.
        {"obsidian": "C:\\\\Users\\\\you\\\\AppData\\\\Local\\\\Obsidian\\\\Obsidian.exe"}
"""
from __future__ import annotations

import argparse
import asyncio
import contextlib
import difflib
import json
import os
import platform
import shutil
import subprocess
import sys
import threading
import time
import urllib.parse
import webbrowser

import numpy as np
import sounddevice as sd
from aiohttp import WSMsgType, web
from google import genai
from google.genai import types

HERE = os.path.dirname(os.path.abspath(__file__))
SYSTEM_OS = platform.system()                    # Windows / Darwin / Linux
IN_RATE, OUT_RATE = 16000, 24000
IN_BLOCK, OUT_BLOCK = 512, 480                   # 32 ms in, 20 ms out
BANDS = 32
FPS = 50

# --------------------------------------------------------------------------- tools
# name -> (windows, mac, linux). Only these (plus apps.json) can ever be launched.
BUILTIN_APPS = {
    "notepad": ("notepad.exe", "TextEdit", "gedit"),
    "calculator": ("calc.exe", "Calculator", "gnome-calculator"),
    "paint": ("mspaint.exe", "Preview", "pinta"),
    "file explorer": ("explorer.exe", "Finder", "nautilus"),
    "task manager": ("taskmgr.exe", "Activity Monitor", "gnome-system-monitor"),
    "settings": ("ms-settings:", "System Settings", "gnome-control-center"),
    "terminal": ("wt.exe", "Terminal", "gnome-terminal"),
    "chrome": ("chrome.exe", "Google Chrome", "google-chrome"),
    "edge": ("msedge.exe", "Microsoft Edge", "microsoft-edge"),
    "firefox": ("firefox.exe", "Firefox", "firefox"),
    "vs code": ("code.cmd", "Visual Studio Code", "code"),
    "spotify": ("spotify.exe", "Spotify", "spotify"),
    "word": ("winword.exe", "Microsoft Word", "libreoffice --writer"),
    "excel": ("excel.exe", "Microsoft Excel", "libreoffice --calc"),
    "powerpoint": ("powerpnt.exe", "Microsoft PowerPoint", "libreoffice --impress"),
}
ALIASES = {"vscode": "vs code", "visual studio code": "vs code", "code": "vs code", "calc": "calculator",
           "explorer": "file explorer", "files": "file explorer", "microsoft edge": "edge",
           "google chrome": "chrome", "browser": "chrome", "cmd": "terminal", "powershell": "terminal"}


def _load_user_apps() -> dict[str, str]:
    try:
        with open(os.path.join(HERE, "apps.json"), encoding="utf-8") as f:
            return {str(k).lower().strip(): str(v) for k, v in json.load(f).items()}
    except (OSError, ValueError):
        return {}


USER_APPS = _load_user_apps()


def _platform_target(entry: tuple[str, str, str]) -> str:
    return entry[0] if SYSTEM_OS == "Windows" else entry[1] if SYSTEM_OS == "Darwin" else entry[2]


def app_names() -> list[str]:
    return sorted(set(BUILTIN_APPS) | set(USER_APPS))


def resolve_app(name: str) -> tuple[str | None, str | None]:
    key = name.lower().strip()
    for p in ("open ", "launch ", "start ", "the "):
        key = key.removeprefix(p)
    key = ALIASES.get(key.removesuffix(".exe").strip(), key.removesuffix(".exe").strip())
    if key in USER_APPS:
        return key, USER_APPS[key]
    if key in BUILTIN_APPS:
        return key, _platform_target(BUILTIN_APPS[key])
    close = difflib.get_close_matches(key, app_names(), n=1, cutoff=0.78)   # speech-recognition slips
    if close:
        k = close[0]
        return k, USER_APPS[k] if k in USER_APPS else _platform_target(BUILTIN_APPS[k])
    return None, None


def _launch(target: str) -> None:
    """Start a program without waiting for it and without a shell."""
    if SYSTEM_OS == "Windows":
        try:
            os.startfile(target)                      # ShellExecute: App Paths, .exe, ms-settings:, full paths
            return
        except OSError:
            pass
    elif SYSTEM_OS == "Darwin":
        subprocess.Popen(["open", "-a", target])
        return
    parts = target.split()
    exe = shutil.which(parts[0])
    if not exe:
        raise FileNotFoundError(f"{parts[0]} is not installed or not on PATH")
    subprocess.Popen([exe, *parts[1:]], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                     stderr=subprocess.DEVNULL, start_new_session=(SYSTEM_OS != "Windows"))


def tool_open_app(name: str = "") -> dict:
    key, target = resolve_app(str(name)[:80])
    if not target:
        return {"ok": False, "error": f"'{name}' is not an allowed app", "allowed": app_names()}
    _launch(target)
    return {"ok": True, "opened": key}


def tool_open_url(url: str = "") -> dict:
    u = urllib.parse.urlparse(str(url).strip()[:500])
    if u.scheme not in ("http", "https") or not u.netloc:
        return {"ok": False, "error": "only full http/https URLs are allowed"}
    webbrowser.open(u.geturl())
    return {"ok": True, "opened": u.netloc}


def tool_search_web(query: str = "") -> dict:
    q = str(query).strip()[:200]
    if not q:
        return {"ok": False, "error": "empty query"}
    webbrowser.open("https://www.google.com/search?q=" + urllib.parse.quote_plus(q))
    return {"ok": True, "searched": q}


def tool_get_time() -> dict:
    now = time.localtime()
    return {"ok": True, "time": time.strftime("%I:%M %p", now), "date": time.strftime("%A, %d %B %Y", now)}


TOOL_FUNCS = {"open_app": tool_open_app, "open_url": tool_open_url,
              "search_web": tool_search_web, "get_time": tool_get_time}


def _schema(**props: str) -> types.Schema:
    return types.Schema(type=types.Type.OBJECT, required=list(props),
                        properties={k: types.Schema(type=types.Type.STRING, description=v) for k, v in props.items()})


TOOLS = types.Tool(function_declarations=[
    types.FunctionDeclaration(name="open_app", description="Open an application on the user's computer.",
                              parameters=_schema(name="Application name, e.g. notepad, chrome, spotify")),
    types.FunctionDeclaration(name="open_url", description="Open a web page in the default browser.",
                              parameters=_schema(url="Full http or https URL")),
    types.FunctionDeclaration(name="search_web", description="Search Google in the default browser.",
                              parameters=_schema(query="Search query")),
    types.FunctionDeclaration(name="get_time", description="Get the current local time and date."),
])


def system_prompt() -> str:
    return ("You are Jarvis, a fast voice assistant on the user's computer. Reply in one short spoken sentence. "
            "Call a tool immediately when the user asks to open an app, open a website, search the web or "
            "asks the time; do not ask for confirmation for these. Apps you can open: "
            + ", ".join(app_names()) + ". If asked for something outside these tools, say you can't do that yet.")


# --------------------------------------------------------------------------- audio + spectrum
class BandAnalyzer:
    """PCM block -> BANDS log-spaced levels in 0..1, fast attack and slow decay."""

    def __init__(self, rate: int, size: int, n: int = BANDS, fmin: float = 80.0, fmax: float = 7500.0):
        self.size, self.n = size, n
        self.window = np.hanning(size).astype(np.float32)
        freqs = np.fft.rfftfreq(size, 1.0 / rate)
        edges = np.geomspace(fmin, min(fmax, rate / 2 * 0.98), n + 1)
        self.idx = []
        for i in range(n):
            sel = np.where((freqs >= edges[i]) & (freqs < edges[i + 1]))[0]
            if not len(sel):
                sel = np.array([min(int(np.searchsorted(freqs, (edges[i] + edges[i + 1]) / 2)), len(freqs) - 1)])
            self.idx.append(sel)
        self.smooth = np.zeros(n, np.float32)

    def __call__(self, pcm: np.ndarray) -> list[float]:
        x = pcm.astype(np.float32) / 32768.0
        x = np.pad(x, (0, self.size - len(x))) if len(x) < self.size else x[: self.size]
        mag = np.abs(np.fft.rfft(x * self.window)) / (self.size / 4)
        raw = np.array([mag[i].mean() for i in self.idx], np.float32)
        level = np.clip((20 * np.log10(raw + 1e-6) + 75) / 60, 0, 1)
        self.smooth = np.where(level > self.smooth, level, self.smooth * 0.8 + level * 0.2)
        return self.smooth.round(2).tolist()


class Mic:
    def __init__(self, loop: asyncio.AbstractEventLoop, device: int | None):
        self.loop, self.device = loop, device
        self.queue: asyncio.Queue[bytes] = asyncio.Queue(maxsize=16)     # ~0.5 s, then oldest is dropped
        self.analyzer = BandAnalyzer(IN_RATE, IN_BLOCK)
        self.bands = [0.0] * BANDS
        self.muted = False
        self.stream = sd.InputStream(samplerate=IN_RATE, channels=1, dtype="int16", blocksize=IN_BLOCK,
                                     latency="low", device=device, callback=self._cb)

    def _cb(self, indata, frames, time_info, status) -> None:
        pcm = indata[:, 0].copy()
        self.bands = self.analyzer(pcm)
        if not self.muted:
            self.loop.call_soon_threadsafe(self._put, pcm.tobytes())

    def _put(self, data: bytes) -> None:
        if self.queue.full():
            self.queue.get_nowait()
        self.queue.put_nowait(data)

    def clear(self) -> None:
        while not self.queue.empty():
            self.queue.get_nowait()


class Player:
    def __init__(self, device: int | None):
        self.buf = bytearray()
        self.lock = threading.Lock()
        self.analyzer = BandAnalyzer(OUT_RATE, OUT_BLOCK)
        self.bands = [0.0] * BANDS
        self.active = False
        self.stream = sd.OutputStream(samplerate=OUT_RATE, channels=1, dtype="int16", blocksize=OUT_BLOCK,
                                      latency="low", device=device, callback=self._cb)

    def _cb(self, outdata, frames, time_info, status) -> None:
        need = frames * 2
        with self.lock:
            chunk = bytes(self.buf[:need])
            del self.buf[:need]
        self.active = len(chunk) > 0
        if len(chunk) < need:
            chunk += b"\x00" * (need - len(chunk))
        pcm = np.frombuffer(chunk, dtype=np.int16)
        outdata[:] = pcm.reshape(-1, 1)
        self.bands = self.analyzer(pcm)

    def push(self, data: bytes) -> None:
        with self.lock:
            self.buf.extend(data)

    def flush(self) -> None:                      # barge-in: stop talking right now
        with self.lock:
            self.buf.clear()


# --------------------------------------------------------------------------- assistant + server
INDEX_HTML = r"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Jarvis Live</title>
<style>
:root{color-scheme:dark;--bg:#05080f;--fg:#d6e4ff;--mic:#38e8ff;--ai:#ff4fd8;--dim:#6b7a99}
*{box-sizing:border-box}
body{margin:0;height:100vh;display:grid;grid-template-rows:auto 1fr auto;background:var(--bg);color:var(--fg);font:14px system-ui,sans-serif}
header{display:flex;justify-content:space-between;align-items:center;padding:12px 18px}
#state{letter-spacing:.25em;text-transform:uppercase;color:var(--mic);font-weight:600}
#lat{color:var(--dim);margin-left:14px;font-variant-numeric:tabular-nums}
button{background:#0d1626;color:var(--fg);border:1px solid #243556;border-radius:8px;padding:7px 14px;cursor:pointer}
button.on{border-color:var(--ai);color:var(--ai)}
main{min-height:0}canvas{width:100%;height:100%;display:block}
#log{max-height:30vh;overflow:auto;padding:10px 18px;border-top:1px solid #16213a;line-height:1.5}
.u{color:var(--mic)}.a{color:var(--ai)}.t{color:#ffd166;font-family:ui-monospace,monospace;font-size:12px}.e{color:#ff6b6b}
</style></head><body>
<header><div><span id="state">connecting</span><span id="lat"></span></div><button id="mute">Mute mic</button></header>
<main><canvas id="cv"></canvas></main><div id="log"></div>
<script>
const cv=document.getElementById('cv'),ctx=cv.getContext('2d'),logEl=document.getElementById('log');
const N=32;let mic=Array(N).fill(0),ai=Array(N).fill(0),tm=mic.slice(),ta=ai.slice();
function resize(){const r=cv.getBoundingClientRect(),d=devicePixelRatio||1;cv.width=r.width*d;cv.height=r.height*d}
addEventListener('resize',resize);resize();
function ring(v,r0,len,col,cx,cy,d){const n=v.length*2;ctx.strokeStyle=col;ctx.lineWidth=3*d;ctx.lineCap='round';
 for(let i=0;i<n;i++){const x=v[i<v.length?i:n-1-i],a=i/n*Math.PI*2-Math.PI/2,r1=r0+3*d+x*len;
  ctx.beginPath();ctx.moveTo(cx+Math.cos(a)*r0,cy+Math.sin(a)*r0);ctx.lineTo(cx+Math.cos(a)*r1,cy+Math.sin(a)*r1);ctx.stroke();}}
function frame(){const d=devicePixelRatio||1,w=cv.width,h=cv.height,cx=w/2,cy=h/2,m=Math.min(w,h)/2;
 for(let i=0;i<N;i++){mic[i]+=(tm[i]-mic[i])*.55;ai[i]+=(ta[i]-ai[i])*.55}
 ctx.clearRect(0,0,w,h);ring(mic,m*.34,m*.22,'#38e8ff',cx,cy,d);ring(ai,m*.62,m*.34,'#ff4fd8',cx,cy,d);
 requestAnimationFrame(frame)}
frame();
const cur={u:null,a:null};
function line(cls,text){const e=document.createElement('div');e.className=cls;e.textContent=text;logEl.append(e);logEl.scrollTop=logEl.scrollHeight;return e}
function addText(who,t){if(who==='u')cur.a=null;if(!cur[who])cur[who]=line(who,(who==='u'?'You: ':'Jarvis: '));cur[who].textContent+=t;logEl.scrollTop=logEl.scrollHeight}
const stEl=document.getElementById('state'),latEl=document.getElementById('lat'),mb=document.getElementById('mute');let ws;
function connect(){ws=new WebSocket('ws://'+location.host+'/ws');
 ws.onclose=()=>{stEl.textContent='reconnecting';setTimeout(connect,800)};
 ws.onmessage=ev=>{const m=JSON.parse(ev.data);
  if(m.t==='spec'){tm=m.m;ta=m.a}
  else if(m.t==='state'){stEl.textContent=m.s;mb.classList.toggle('on',m.s==='muted')}
  else if(m.t==='tx')addText(m.who,m.text)
  else if(m.t==='turn'){cur.u=cur.a=null}
  else if(m.t==='tool')line('t','tool '+m.name+'('+JSON.stringify(m.args)+') -> '+JSON.stringify(m.result)+'  '+m.ms+' ms')
  else if(m.t==='lat')latEl.textContent='first audio ~'+m.ms+' ms'
  else if(m.t==='err')line('e',m.msg)}}
connect();
mb.onclick=()=>{const on=!mb.classList.contains('on');ws.send(JSON.stringify({t:'mute',on}))};
</script></body></html>"""


def make_client(endpoint: str):
    raw = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or ""
    key = raw.strip().strip("\"'").strip()
    if not key:
        sys.exit('No key found. In PowerShell run:  $env:GEMINI_API_KEY = "your-key"   (this window only)')
    vertex = endpoint == "vertex" or (endpoint == "auto" and key.startswith("AQ."))
    client = genai.Client(vertexai=True, api_key=key) if vertex else genai.Client(api_key=key)
    return client, vertex


class Reconnect(Exception):
    pass


class Assistant:
    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.client, vertex = make_client(args.endpoint)
        self.model = args.model or ("gemini-live-2.5-flash-native-audio" if vertex
                                    else "gemini-3.1-flash-live-preview")
        self.clients: set[web.WebSocketResponse] = set()
        self.allowed_hosts = {f"127.0.0.1:{args.port}", f"localhost:{args.port}"}
        self.handle: str | None = None            # session-resumption handle
        self.connected = False
        self.busy = 0                             # tool calls in flight
        self.t_user = 0.0
        self.awaiting_first = False
        self.loop: asyncio.AbstractEventLoop | None = None
        self.mic: Mic | None = None
        self.player: Player | None = None

    # ---- UI fan-out
    async def broadcast(self, obj: dict) -> None:
        if not self.clients:
            return
        text = json.dumps(obj, separators=(",", ":"))
        for ws in list(self.clients):
            try:
                await ws.send_str(text)
            except Exception:
                self.clients.discard(ws)

    def state(self) -> str:
        if not self.connected:
            return "connecting"
        if self.busy:
            return "working"
        if self.player and self.player.active:
            return "speaking"
        if self.mic and self.mic.muted:
            return "muted"
        return "listening"

    async def ticker(self) -> None:
        last = ""
        while True:
            await asyncio.sleep(1 / FPS)
            if not self.clients:
                continue
            s = self.state()
            if s != last:
                last = s
                await self.broadcast({"t": "state", "s": s})
            await self.broadcast({"t": "spec", "m": self.mic.bands, "a": self.player.bands})

    # ---- Live API
    def live_config(self) -> types.LiveConnectConfig:
        kw: dict = dict(
            response_modalities=["AUDIO"],
            system_instruction=system_prompt(),
            tools=[TOOLS],
            speech_config=types.SpeechConfig(voice_config=types.VoiceConfig(
                prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name=self.args.voice))),
            input_audio_transcription=types.AudioTranscriptionConfig(),
            output_audio_transcription=types.AudioTranscriptionConfig(),
            realtime_input_config=types.RealtimeInputConfig(
                automatic_activity_detection=types.AutomaticActivityDetection(
                    start_of_speech_sensitivity=types.StartSensitivity.START_SENSITIVITY_HIGH,
                    end_of_speech_sensitivity=types.EndSensitivity.END_SENSITIVITY_HIGH,
                    prefix_padding_ms=20, silence_duration_ms=300)),
        )
        if self.args.minimal:                     # bisecting a 1007 error: keep only the essentials
            for k in ("input_audio_transcription", "output_audio_transcription", "realtime_input_config"):
                kw.pop(k)
        if not (self.args.no_resume or self.args.minimal):   # lets conversations outlive the session limit
            kw["session_resumption"] = types.SessionResumptionConfig(handle=self.handle)
            kw["context_window_compression"] = types.ContextWindowCompressionConfig(
                sliding_window=types.SlidingWindow())
        return types.LiveConnectConfig(**kw)

    async def send_audio(self, session) -> None:
        while True:
            chunk = await self.mic.queue.get()
            await session.send_realtime_input(audio=types.Blob(data=chunk, mime_type=f"audio/pcm;rate={IN_RATE}"))

    async def run_tools(self, session, calls) -> None:
        async def one(fc):
            t0 = time.perf_counter()
            fn, args = TOOL_FUNCS.get(fc.name), dict(fc.args or {})
            try:
                result = await asyncio.to_thread(fn, **args) if fn else {"ok": False, "error": "unknown tool"}
            except Exception as exc:
                result = {"ok": False, "error": str(exc)[:120]}
            ms = round((time.perf_counter() - t0) * 1000)
            event = {"t": "tool", "name": fc.name, "args": args, "result": result, "ms": ms}
            return types.FunctionResponse(id=fc.id, name=fc.name, response=result), event

        self.busy += 1
        try:
            done = await asyncio.gather(*(one(fc) for fc in calls))
            await session.send_tool_response(function_responses=[r for r, _ in done])   # model first, UI second
            for _, event in done:
                print(f"[tool] {event['name']}({event['args']}) -> {event['result']} ({event['ms']} ms)")
                await self.broadcast(event)
        finally:
            self.busy -= 1

    async def receive(self, session) -> None:
        while True:                                # receive() ends after every turn, so loop
            async for msg in session.receive():
                if msg.data:
                    if self.awaiting_first:
                        self.awaiting_first = False
                        await self.broadcast({"t": "lat", "ms": round((time.perf_counter() - self.t_user) * 1000)})
                    self.player.push(msg.data)
                sc = msg.server_content
                if sc:
                    if sc.interrupted:
                        self.player.flush()
                    if sc.input_transcription and sc.input_transcription.text:
                        self.t_user, self.awaiting_first = time.perf_counter(), True
                        await self.broadcast({"t": "tx", "who": "u", "text": sc.input_transcription.text})
                    if sc.output_transcription and sc.output_transcription.text:
                        await self.broadcast({"t": "tx", "who": "a", "text": sc.output_transcription.text})
                    if sc.turn_complete:
                        self.awaiting_first = False
                        await self.broadcast({"t": "turn"})
                if msg.tool_call and msg.tool_call.function_calls:
                    asyncio.create_task(self.run_tools(session, msg.tool_call.function_calls))
                upd = getattr(msg, "session_resumption_update", None)
                if upd and upd.resumable and upd.new_handle:
                    self.handle = upd.new_handle
                if getattr(msg, "go_away", None):
                    raise Reconnect("server asked us to reconnect")

    async def session_loop(self) -> None:
        backoff = 0.5
        while True:
            try:
                self.mic.clear()
                async with self.client.aio.live.connect(model=self.model, config=self.live_config()) as session:
                    self.connected, backoff = True, 0.5
                    print(f"Connected to {self.model}. Speak any time.")
                    async with asyncio.TaskGroup() as tg:
                        tg.create_task(self.send_audio(session))
                        tg.create_task(self.receive(session))
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                msg = str(exc.exceptions[0] if isinstance(exc, BaseExceptionGroup) else exc)[:200]
                print(f"[session] {msg} - reconnecting in {backoff:.1f}s")
                await self.broadcast({"t": "err", "msg": f"connection: {msg}"})
            finally:
                self.connected = False
                self.player.flush()
            await asyncio.sleep(backoff)
            backoff = min(backoff * 2, 8)

    # ---- startup probe: find an endpoint + model + config that the key really accepts
    async def autodetect(self) -> None:
        raw = (os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or "").strip().strip("\"'")
        order = ["vertex", "developer"] if raw.startswith("AQ.") else ["developer", "vertex"]
        if self.args.endpoint != "auto":
            order = [self.args.endpoint]
        candidates = {
            "vertex": ["gemini-live-2.5-flash-native-audio", "gemini-live-2.5-flash-preview-native-audio-09-2025",
                       "gemini-live-2.5-flash"],
            "developer": ["gemini-3.1-flash-live-preview", "gemini-2.5-flash-native-audio-preview-12-2025",
                          "gemini-2.5-flash-native-audio-preview-09-2025", "gemini-live-2.5-flash-preview"],
        }
        original, failures = self.args.minimal, []
        print("Finding a Live API setup that works with your key (a few seconds)...")
        for ep in order:
            client, _ = make_client(ep)
            for model in ([self.args.model] if self.args.model else candidates[ep]):
                for minimal in ([True] if original else [False, True]):
                    self.args.minimal = minimal
                    label = f"{ep} / {model} / {'minimal' if minimal else 'full'}"
                    try:
                        async with client.aio.live.connect(model=model, config=self.live_config()) as session:
                            try:                      # a rejected setup closes the socket right away
                                await asyncio.wait_for(session.receive().__anext__(), 1.5)
                            except (asyncio.TimeoutError, StopAsyncIteration):
                                pass                  # nothing arrived and no error: connection is healthy
                        self.client, self.model = client, model
                        cmd = f"python jarvis_live.py --endpoint {ep} --model {model}" + (" --minimal" if minimal else "")
                        print(f"[probe] OK: {label}\nNext time you can skip the search with:\n  {cmd} --no-probe")
                        return
                    except Exception as exc:
                        why = str(exc.exceptions[0] if isinstance(exc, BaseExceptionGroup) else exc)[:110]
                        failures.append(f"  {label}: {why}")
                        print(f"[probe] failed: {label}: {why}")
        self.args.minimal = original
        sys.exit("No setup worked with this key. Summary:\n" + "\n".join(failures) +
                 "\nCheck the key (create a fresh one in Google AI Studio) and that it has Live API access.")

    # ---- web server
    async def index(self, request: web.Request) -> web.Response:
        if request.headers.get("Host") not in self.allowed_hosts:
            return web.Response(status=403, text="forbidden")
        return web.Response(text=INDEX_HTML, content_type="text/html")

    async def ws_handler(self, request: web.Request) -> web.StreamResponse:
        origin = request.headers.get("Origin")
        if request.headers.get("Host") not in self.allowed_hosts or (
                origin and urllib.parse.urlparse(origin).netloc not in self.allowed_hosts):
            return web.Response(status=403, text="forbidden")
        ws = web.WebSocketResponse(heartbeat=20)
        await ws.prepare(request)
        self.clients.add(ws)
        try:
            async for m in ws:
                if m.type == WSMsgType.TEXT:
                    try:
                        data = json.loads(m.data)
                    except ValueError:
                        continue
                    if data.get("t") == "mute":
                        self.mic.muted = bool(data.get("on"))
        finally:
            self.clients.discard(ws)
        return ws

    async def run(self) -> None:
        self.loop = asyncio.get_running_loop()
        if not self.args.no_probe:
            await self.autodetect()
        self.mic, self.player = Mic(self.loop, self.args.mic), Player(self.args.speaker)
        app = web.Application()
        app.router.add_get("/", self.index)
        app.router.add_get("/ws", self.ws_handler)
        runner = web.AppRunner(app, access_log=None)
        await runner.setup()
        await web.TCPSite(runner, "127.0.0.1", self.args.port).start()
        url = f"http://127.0.0.1:{self.args.port}"
        print(f"Dashboard: {url}   (Ctrl+C to stop)")
        if not self.args.no_browser:
            webbrowser.open(url)
        self.mic.stream.start()
        self.player.stream.start()
        tasks = [asyncio.create_task(self.ticker()), asyncio.create_task(self.session_loop())]
        try:
            await asyncio.gather(*tasks)
        finally:
            for t in tasks:
                t.cancel()
            self.mic.stream.stop()
            self.player.stream.stop()
            await runner.cleanup()


def main() -> None:
    ap = argparse.ArgumentParser(description="Real-time Gemini Live voice assistant")
    ap.add_argument("--model", default=None, help="Live model name (default depends on key type)")
    ap.add_argument("--endpoint", default="auto", choices=["auto", "vertex", "developer"])
    ap.add_argument("--voice", default="Puck")
    ap.add_argument("--mic", type=int, default=None, help="input device index")
    ap.add_argument("--speaker", type=int, default=None, help="output device index")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no-browser", action="store_true")
    ap.add_argument("--no-resume", action="store_true", help="disable session resumption and compression")
    ap.add_argument("--minimal", action="store_true",
                    help="send only audio + tools + prompt (no transcripts, VAD tuning or resumption)")
    ap.add_argument("--no-probe", action="store_true", help="skip the startup search for a working setup")
    ap.add_argument("--list-devices", action="store_true")
    args = ap.parse_args()
    if args.list_devices:
        print(sd.query_devices())
        return
    if sys.version_info < (3, 11):
        sys.exit("Python 3.11 or newer is required (asyncio.TaskGroup).")
    with contextlib.suppress(KeyboardInterrupt):
        asyncio.run(Assistant(args).run())


if __name__ == "__main__":
    main()
