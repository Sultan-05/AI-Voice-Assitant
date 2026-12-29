#!/usr/bin/env python3
"""
jarvis_local.py - the same Jarvis dashboard, spectrum and safe OS tools, with NO cloud API key.

  mic -> energy VAD -> faster-whisper (local STT) -+-> fast path: "open notepad" runs instantly
                                                   +-> Ollama (local LLM, tool calling) -> tools
  reply text -> pyttsx3 (local voice) -> speaker, spectrum computed from the audio actually played

Put this file in the same folder as jarvis_live.py (it reuses its dashboard, audio classes and tools).

Setup (Python 3.11+):
    python -m pip install faster-whisper pyttsx3 numpy sounddevice aiohttp google-genai
    ollama pull qwen3.5:4b          # or any tool-capable model you have: run  ollama list
Run:
    python jarvis_local.py --list-devices
    python jarvis_local.py                                  # opens http://127.0.0.1:8765, just talk
    python jarvis_local.py --model llama3.2:3b --whisper tiny.en --mic 1 --speaker 4

(google-genai is only imported because jarvis_live.py imports it; no Gemini key is ever read or used.)

Latency (honest numbers): voice -> action for commands like "open notepad" is about 0.8-1.2 s on a normal
laptop CPU (about 0.4 s waiting for you to stop talking, 0.2-0.5 s speech recognition, then the action runs at once).
Open-ended chat goes through the local LLM and depends on your hardware. The assistant does not listen while it
speaks (use short replies), so it cannot be interrupted mid-sentence.
"""
from __future__ import annotations

import argparse
import asyncio
import collections
import contextlib
import os
import queue
import re
import sys
import tempfile
import threading
import time
import json
import wave
import webbrowser

import aiohttp
import numpy as np
import sounddevice as sd
from aiohttp import web

from jarvis_live import OUT_RATE, Assistant, Mic, Player, TOOL_FUNCS, app_names, resolve_app

IN_RATE, IN_BLOCK = 16000, 512
PRE, START, END, MAXC = 8, 3, 13, 375            # pre-roll 256 ms, start 96 ms, end ~416 ms, max ~12 s
SENT = re.compile(r"[.!?](?:\s|$)|\n")
NOISE_TEXT = {"you", "thank you", "thanks for watching", "thanks"}

OPEN_RE = re.compile(r"^(?:hey\s+)?(?:jarvis[,\s]+)?(?:please\s+)?(?:open|launch|start|run)\s+(?:the\s+)?(.+?)[\s.!?]*$", re.I)
SEARCH_RE = re.compile(r"^(?:hey\s+)?(?:jarvis[,\s]+)?(?:please\s+)?(?:search(?:\s+the\s+web)?(?:\s+for)?|google|look\s+up)\s+(.+?)[\s.!?]*$", re.I)
TIME_RE = re.compile(r"what(?:'s|\s+is)\s+the\s+(?:time|date)|what\s+time\s+is\s+it", re.I)


def _tool(tool_name: str, desc: str, /, **props: str) -> dict:
    return {"type": "function", "function": {"name": tool_name, "description": desc, "parameters": {
        "type": "object", "required": list(props),
        "properties": {k: {"type": "string", "description": v} for k, v in props.items()}}}}


OLLAMA_TOOLS = [
    _tool("open_app", "Open an application on the user's computer.", name="Application name, e.g. notepad, chrome"),
    _tool("open_url", "Open a web page in the default browser.", url="Full http or https URL"),
    _tool("search_web", "Search Google in the default browser.", query="Search query"),
    _tool("get_time", "Get the current local time and date."),
]


def llm_system() -> str:
    return ("You are Jarvis, a fast voice assistant on the user's computer. Answer in one short sentence, plain text, "
            "no markdown. When asked to open an app, open a website, search the web or tell the time, call the matching "
            "tool at once without asking. Apps you can open: " + ", ".join(app_names()) + ".")


def confirm_text(name: str, res: dict) -> str:
    if not res.get("ok"):
        return "I can't open that app." if name == "open_app" else "Sorry, I can't do that."
    return {"open_app": f"Opening {res.get('opened')}.", "open_url": f"Opening {res.get('opened')}.",
            "search_web": f"Searching for {res.get('searched')}.",
            "get_time": f"It is {res.get('time')} on {res.get('date')}."}.get(name, "Done.")


def read_wav_24k(path: str) -> bytes:
    with wave.open(path, "rb") as w:
        ch, sw, rate, raw = w.getnchannels(), w.getsampwidth(), w.getframerate(), w.readframes(w.getnframes())
    if sw != 2:
        raise ValueError(f"unsupported wav sample width {sw}")
    x = np.frombuffer(raw, np.int16).reshape(-1, ch)[:, 0].astype(np.float32)
    if rate != OUT_RATE and len(x):
        t = np.arange(int(len(x) * OUT_RATE / rate)) * (rate / OUT_RATE)
        x = np.interp(t, np.arange(len(x)), x)
    return x.astype(np.int16).tobytes()


class LocalAssistant(Assistant):
    """Reuses the dashboard server, WebSocket, spectrum ticker and state from jarvis_live.Assistant."""

    def __init__(self, args: argparse.Namespace):          # deliberately skips Assistant.__init__ (needs an API key)
        self.args = args
        self.clients: set[web.WebSocketResponse] = set()
        self.allowed_hosts = {f"127.0.0.1:{args.port}", f"localhost:{args.port}"}
        self.connected = False
        self.busy = 0
        self.mic: Mic | None = None
        self.player: Player | None = None
        self.loop: asyncio.AbstractEventLoop | None = None
        self.http: aiohttp.ClientSession | None = None
        self.stt = None
        self.llm_ok = False
        self.history: list[dict] = []
        self.tts_q: queue.Queue[str | None] = queue.Queue()
        self.tts_pending = 0
        self.tts_lock = threading.Lock()
        self.hold_until = 0.0
        self.t_end = 0.0
        self.first_pending = False

    # ---- speaking state (half-duplex: the mic is ignored while we talk)
    def speaking(self) -> bool:
        s = self.player.active or self.tts_pending > 0
        if s:
            self.hold_until = time.time() + 0.35
        return s or time.time() < self.hold_until

    def say(self, text: str) -> None:
        text = text.strip()
        if not text:
            return
        with self.tts_lock:
            self.tts_pending += 1
        self.tts_q.put(text)
        asyncio.ensure_future(self.broadcast({"t": "tx", "who": "a", "text": text + " "}))

    def tts_worker(self) -> None:
        with contextlib.suppress(Exception):
            import comtypes
            comtypes.CoInitialize()
        import pyttsx3
        engine = pyttsx3.init()
        engine.setProperty("rate", self.args.rate)
        if self.args.tts_voice:
            for v in engine.getProperty("voices"):
                if self.args.tts_voice.lower() in v.name.lower():
                    engine.setProperty("voice", v.id)
                    break
        while True:
            text = self.tts_q.get()
            if text is None:
                return
            fd, path = tempfile.mkstemp(suffix=".wav")
            os.close(fd)
            try:
                engine.save_to_file(text, path)
                engine.runAndWait()
                self.player.push(read_wav_24k(path))
                if self.first_pending:
                    self.first_pending = False
                    ms = round((time.perf_counter() - self.t_end) * 1000)
                    print(f"[latency] end of speech -> first audio: {ms} ms")
                    asyncio.run_coroutine_threadsafe(self.broadcast({"t": "lat", "ms": ms}), self.loop)
            except Exception as exc:
                print(f"[tts] {exc}")
            finally:
                with contextlib.suppress(OSError):
                    os.remove(path)
                with self.tts_lock:
                    self.tts_pending -= 1

    # ---- speech to text
    def transcribe(self, pcm: np.ndarray) -> str:
        x = pcm.astype(np.float32) / 32768.0
        segs, _ = self.stt.transcribe(x, language=self.args.lang or None, beam_size=1, vad_filter=False,
                                      condition_on_previous_text=False, without_timestamps=True)
        return " ".join(s.text.strip() for s in segs).strip()

    # ---- actions
    def fast_path(self, text: str) -> tuple[str, dict] | None:
        if m := OPEN_RE.match(text):
            if resolve_app(m.group(1))[1]:
                return "open_app", {"name": m.group(1)}
        if m := SEARCH_RE.match(text):
            return "search_web", {"query": m.group(1)}
        if TIME_RE.search(text):
            return "get_time", {}
        return None

    async def run_tool(self, name: str, args: dict) -> dict:
        t0 = time.perf_counter()
        fn = TOOL_FUNCS.get(name)
        try:
            res = await asyncio.to_thread(fn, **args) if fn else {"ok": False, "error": "unknown tool"}
        except Exception as exc:
            res = {"ok": False, "error": str(exc)[:120]}
        ms = round((time.perf_counter() - t0) * 1000)
        print(f"[tool] {name}({args}) -> {res} ({ms} ms)")
        await self.broadcast({"t": "tool", "name": name, "args": args, "result": res, "ms": ms})
        return res

    async def ask_llm(self, text: str) -> str:
        if not self.llm_ok:
            self.say("I can't reach the language model. Is Ollama running?")
            return ""
        self.history.append({"role": "user", "content": text})
        body = {"model": self.args.model, "stream": True, "think": False, "keep_alive": "30m",
                "messages": [{"role": "system", "content": llm_system()}, *self.history[-8:]],
                "tools": OLLAMA_TOOLS, "options": {"temperature": 0.3, "num_predict": 160}}
        buf, said, calls, t0 = "", [], [], time.perf_counter()
        async with self.http.post(f"{self.args.host}/api/chat", json=body) as r:
            if r.status != 200:
                raise RuntimeError(f"Ollama HTTP {r.status}: {(await r.text())[:120]}")
            async for raw in r.content:
                if not raw.strip():
                    continue
                msg = json.loads(raw).get("message", {})
                if msg.get("content"):
                    if not said and not buf:
                        print(f"[latency] LLM first token: {round((time.perf_counter() - t0) * 1000)} ms")
                    buf += msg["content"]
                    while m := SENT.search(buf):
                        sentence, buf = buf[:m.end()].strip(), buf[m.end():]
                        said.append(sentence)
                        self.say(sentence)
                calls += [tc["function"] for tc in msg.get("tool_calls") or []]
        if buf.strip():
            said.append(buf.strip())
            self.say(buf.strip())
        for fc in calls:
            res = await self.run_tool(fc["name"], dict(fc.get("arguments") or {}))
            if not said:                                   # confirm without a second LLM round trip
                line = confirm_text(fc["name"], res)
                said.append(line)
                self.say(line)
        reply = " ".join(said)
        self.history.append({"role": "assistant", "content": reply or "Done."})
        del self.history[:-12]
        return reply

    async def handle(self, audio: np.ndarray, t_end: float) -> None:
        self.busy += 1
        self.t_end, self.first_pending = t_end, True
        try:
            t0 = time.perf_counter()
            text = await asyncio.to_thread(self.transcribe, audio)
            print(f"[latency] speech recognition: {round((time.perf_counter() - t0) * 1000)} ms")
            if not re.search(r"\w", text) or re.sub(r"[^\w\s]", "", text).strip().lower() in NOISE_TEXT:
                self.first_pending = False
                return
            print(f"You: {text}")
            await self.broadcast({"t": "tx", "who": "u", "text": text})
            fast = self.fast_path(text)
            if fast:
                res = await self.run_tool(*fast)
                self.say(confirm_text(fast[0], res))
            else:
                try:
                    await self.ask_llm(text)
                except Exception as exc:
                    print(f"[llm] {exc}")
                    self.say("Sorry, the language model failed.")
            await self.broadcast({"t": "turn"})
        finally:
            self.busy -= 1

    # ---- continuous listening with an energy endpointer
    async def listen_loop(self) -> None:
        pre: collections.deque[bytes] = collections.deque(maxlen=PRE)
        buf: list[bytes] = []
        active, voiced, silent, floor = False, 0, 0, 0.01
        while True:
            chunk = await self.mic.queue.get()
            if self.speaking():
                pre.clear(), buf.clear()
                active, voiced, silent = False, 0, 0
                continue
            x = np.frombuffer(chunk, np.int16).astype(np.float32) / 32768.0
            rms, thr = float(np.sqrt(np.mean(x * x))), max(0.012, floor * 3.0)
            if not active:
                pre.append(chunk)
                if rms > thr:
                    voiced += 1
                else:
                    voiced, floor = 0, 0.97 * floor + 0.03 * rms
                if voiced >= START:
                    active, buf, silent = True, list(pre), 0
            else:
                buf.append(chunk)
                silent = 0 if rms > thr * 0.6 else silent + 1
                if silent >= END or len(buf) >= MAXC:
                    t_end = time.perf_counter() - silent * IN_BLOCK / IN_RATE
                    audio = np.frombuffer(b"".join(buf), np.int16)
                    pre.clear(), buf.clear()
                    active, voiced, silent = False, 0, 0
                    if len(audio) >= 0.35 * IN_RATE:
                        await self.handle(audio, t_end)
                    self.mic.clear()

    # ---- startup
    async def prepare_llm(self) -> None:
        try:
            async with self.http.get(f"{self.args.host}/api/tags", timeout=aiohttp.ClientTimeout(total=3)) as r:
                names = [m["name"] for m in (await r.json()).get("models", [])]
            if self.args.model not in names and f"{self.args.model}:latest" not in names:
                print(f"[ollama] model '{self.args.model}' not found. Installed: {', '.join(names) or 'none'}.\n"
                      f"         Run:  ollama pull {self.args.model}   or pass --model <name from ollama list>")
                return
            self.llm_ok = True
            async with self.http.post(f"{self.args.host}/api/chat", timeout=aiohttp.ClientTimeout(total=120),
                                      json={"model": self.args.model, "messages": [], "keep_alive": "30m"}) as r:
                await r.read()                          # preload the model so the first answer is fast
            print(f"[ollama] {self.args.model} ready")
        except Exception as exc:
            print(f"[ollama] not reachable at {self.args.host} ({exc}). Voice commands like 'open notepad' still "
                  "work; chat needs Ollama running.")

    async def run(self) -> None:
        self.loop = asyncio.get_running_loop()
        self.http = aiohttp.ClientSession()
        self.mic, self.player = Mic(self.loop, self.args.mic), Player(self.args.speaker)
        app = web.Application()
        app.router.add_get("/", self.index)
        app.router.add_get("/ws", self.ws_handler)
        runner = web.AppRunner(app, access_log=None)
        await runner.setup()
        await web.TCPSite(runner, "127.0.0.1", self.args.port).start()
        url = f"http://127.0.0.1:{self.args.port}"
        print(f"Dashboard: {url}   (Ctrl+C to stop)\nLoading speech model '{self.args.whisper}' (first run downloads it)...")
        if not self.args.no_browser:
            webbrowser.open(url)
        tasks = [asyncio.create_task(self.ticker())]
        self.mic.stream.start()
        self.player.stream.start()
        try:
            from faster_whisper import WhisperModel
            self.stt = await asyncio.to_thread(WhisperModel, self.args.whisper, device="cpu", compute_type="int8")
            threading.Thread(target=self.tts_worker, daemon=True).start()
            await self.prepare_llm()
            self.connected = True
            print("Ready. Speak any time, for example: 'open notepad'.")
            tasks.append(asyncio.create_task(self.listen_loop()))
            await asyncio.gather(*tasks)
        finally:
            for t in tasks:
                t.cancel()
            self.tts_q.put(None)
            self.mic.stream.stop()
            self.player.stream.stop()
            await self.http.close()
            await runner.cleanup()


def main() -> None:
    ap = argparse.ArgumentParser(description="Key-free local voice assistant")
    ap.add_argument("--model", default="qwen3.5:4b", help="Ollama model name (see: ollama list)")
    ap.add_argument("--host", default="http://localhost:11434")
    ap.add_argument("--whisper", default="base.en", help="faster-whisper model: tiny.en (fastest), base.en, small.en")
    ap.add_argument("--lang", default="en", help="speech language code, '' to auto-detect (use a non .en model)")
    ap.add_argument("--rate", type=int, default=185, help="speaking speed (words per minute)")
    ap.add_argument("--tts-voice", default="", help="part of a Windows voice name, e.g. Zira or David")
    ap.add_argument("--mic", type=int, default=None)
    ap.add_argument("--speaker", type=int, default=None)
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no-browser", action="store_true")
    ap.add_argument("--list-devices", action="store_true")
    args = ap.parse_args()
    if args.list_devices:
        print(sd.query_devices())
        return
    with contextlib.suppress(KeyboardInterrupt):
        asyncio.run(LocalAssistant(args).run())


if __name__ == "__main__":
    main()
