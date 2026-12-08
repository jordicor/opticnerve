"""A PIN keypad window on the computer that runs the bridge: the owner types the PIN instead of saying it (pin.py).

Buttons 0-9 for the mouse and, under them, a field for the keyboard; what is typed shows as dots. The model and
the voice provider never see the PIN: the bridge checks it and the model is only told whether it was right.

The window runs in a process of its own (python -m opticnerve.pinpad): Tk wants its own main thread, and a
window that hangs never stalls the pet. They talk in JSON lines over a pipe: the window writes {"ready": true}
once it shows, then {"pin": "..."} for each try, and reads back the bridge's answer ({"result": "accepted" |
"wrong" | "paused" | "locked" | "refused" | "invalid" | "error", ...}); it closes after an accepted or locked PIN
or an error, when the bridge closes the pipe, when its owner closes it, or after PAD_SECONDS. It says what it is
for (a conversation, and where; or a test), so two of them are never mistaken for each other.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import queue
import re
import subprocess
import sys
import threading
from typing import Any, Callable, Dict, List, Optional, Sequence

from . import launcher, pin
from .errors import ConfigError
from .launcher import cli_name

PAD_SECONDS = 180
# The window shows within this, and goes within this once the bridge closes its pipe.
READY_SECONDS = 15.0
CLOSE_SECONDS = 5.0
FINAL_RESULTS = ("accepted", "locked", "error")
PURPOSES = ("conversation", "test")
TEXTS: Dict[str, Dict[str, str]] = {
    "en": {
        "prompt": "Tap your PIN",
        "type_below": "or type it with the keyboard",
        "checking": "Checking...",
        "accepted": "PIN accepted",
        "wrong": "Wrong PIN: {left} more {tries} before {then}",
        "try": "try",
        "tries": "tries",
        "pause": "a pause",
        "lock": "it locks",
        "paused": "Too many wrong tries: try again in {minutes} minutes",
        "locked": "The PIN is locked: unlock it on the computer with {command} pin unlock",
        "refused": "Not now: the conversation is not with the owner, or someone unknown is in view",
        "invalid": "A PIN is {low} to {high} digits",
        "error": "The PIN could not be checked: see the computer",
        "conversation": "For the conversation at: {room}",
        "test": "A test of your PIN: it opens nothing",
    },
    "es": {
        "prompt": "Pulsa tu PIN",
        "type_below": "o escríbelo con el teclado",
        "checking": "Comprobando...",
        "accepted": "PIN correcto",
        "wrong": "PIN incorrecto: {left} {tries} más antes de {then}",
        "try": "intento",
        "tries": "intentos",
        "pause": "una pausa",
        "lock": "que se bloquee",
        "paused": "Demasiados intentos: vuelve a probar dentro de {minutes} minutos",
        "locked": "El PIN está bloqueado: desbloquéalo en el ordenador con {command} pin unlock",
        "refused": "Ahora no: la conversación no es con el dueño, o hay alguien desconocido a la vista",
        "invalid": "Un PIN son de {low} a {high} cifras",
        "error": "No se pudo comprobar el PIN: mira el ordenador",
        "conversation": "Para la conversación en: {room}",
        "test": "Prueba de tu PIN: no abre nada",
    },
}


def available() -> bool:
    """Whether this computer can show the keypad: Tk is installed and, on Linux, there is a display."""
    # The tkinter package ships with Python; its Tk library (_tkinter) may not.
    if importlib.util.find_spec("_tkinter") is None:
        return False
    if sys.platform.startswith("linux") and not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
        return False
    return True


def reply_text(language: str, reply: Dict[str, Any]) -> str:
    """What the window says about the bridge's answer to one try."""
    texts = TEXTS.get(language, TEXTS["en"])
    result = reply.get("result")
    if result == "wrong":
        left = int(reply.get("tries_left", 0))
        return texts["wrong"].format(
            left=left,
            tries=texts["try" if left == 1 else "tries"],
            then=texts["lock" if reply.get("then") == "lock" else "pause"],
        )
    if result == "paused":
        return texts["paused"].format(minutes=reply.get("minutes_left", pin.PAUSE_MINUTES))
    if result == "invalid":
        return texts["invalid"].format(low=pin.MIN_DIGITS, high=pin.MAX_DIGITS)
    if result == "locked":
        return texts["locked"].format(command=cli_name())
    return texts.get(str(result), texts["refused"])


# --- The bridge's side --------------------------------------------------------------------------------


Check = Callable[[str], Dict[str, Any]]


class PinPad:
    """The keypad window, from the bridge's side. open() shows it (and fails when it does not show); each PIN
    typed there goes to ``check`` (its digits; the answer, without anything secret, goes back to the window) on a
    thread of its own, and a failure of ``check`` closes the window and is kept in ``error``; close() takes the
    window away without waiting for it. ``purpose`` ("conversation", at ``room``, or "test") is what the window
    says it is for. ``command`` replaces the window's process (tests)."""

    def __init__(
        self,
        check: Check,
        *,
        language: str = "en",
        title: str = "PIN",
        purpose: str = "conversation",
        room: str = "",
        seconds: float = PAD_SECONDS,
        command: Optional[Sequence[str]] = None,
    ):
        if purpose not in PURPOSES:
            raise ConfigError(f"A keypad is for one of {', '.join(PURPOSES)}; got {purpose!r}")
        self._check = check
        self._command = (
            list(command)
            if command is not None
            else [
                sys.executable,
                "-m",
                "opticnerve.pinpad",
                "--language",
                language,
                "--title",
                title,
                "--purpose",
                purpose,
                "--room",
                room,
                "--seconds",
                f"{seconds:g}",
                "--command",
                cli_name(),
            ]
        )
        self._process: Optional[subprocess.Popen] = None
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()
        # Set when the window says it shows (and, to wake open(), when it went away first).
        self._ready = threading.Event()
        self._shown = False
        self.results: List[str] = []
        self.error: Optional[BaseException] = None

    @property
    def showing(self) -> bool:
        with self._lock:
            return self._process is not None and self._process.poll() is None

    def open(self) -> None:
        """Show the window (nothing new if it is already there); RuntimeError when it does not show."""
        with self._lock:
            if self._process is not None and self._process.poll() is None:
                return
            self._ready.clear()
            self._shown = False
            process = subprocess.Popen(
                self._command,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                encoding="utf-8",
                bufsize=1,
            )
            self._process = process
            self._thread = threading.Thread(target=self._serve, args=(process,), name="tapo-pin-pad", daemon=True)
            self._thread.start()
        self._ready.wait(READY_SECONDS)
        if not self._shown:
            self.close()
            try:
                code: Optional[int] = process.wait(CLOSE_SECONDS)
            except subprocess.TimeoutExpired:
                code = None  # still there, and not showing: close() kills it
            raise RuntimeError(f"The PIN keypad window did not open (exit code {code})")

    def close(self) -> None:
        """Ask the window to go (it does when its pipe closes) and leave; a window that stays is killed later."""
        with self._lock:
            process, self._process = self._process, None
        if process is None:
            return
        try:
            if process.stdin is not None:
                process.stdin.close()
        except OSError:
            pass
        threading.Thread(target=_reap, args=(process,), name="tapo-pin-pad-close", daemon=True).start()

    def wait(self, timeout: Optional[float] = None) -> None:
        """Until the window closed (its owner closed it, a final answer, or its time ran out)."""
        thread = self._thread
        if thread is not None:
            thread.join(timeout)

    def _answer(self, message: Dict[str, Any]) -> Dict[str, Any]:
        try:
            digits = pin.parse_pin(message.get("pin"))
        except ConfigError:
            return {"result": "invalid"}
        try:
            return {key: value for key, value in self._check(digits).items() if key != "hash"}
        except Exception as exc:  # the window closes; whoever opened it sees why (its message has no digits)
            self.error = exc
            return {"result": "error"}

    def _serve(self, process: subprocess.Popen) -> None:
        assert process.stdout is not None and process.stdin is not None
        try:
            for line in process.stdout:
                try:
                    message = json.loads(line)
                except ValueError:
                    continue
                if not isinstance(message, dict):
                    continue
                if message.get("ready"):
                    self._shown = True
                    self._ready.set()
                    continue
                reply = self._answer(message)
                self.results.append(str(reply["result"]))
                process.stdin.write(json.dumps(reply) + "\n")
                process.stdin.flush()
                if reply["result"] == "error":
                    return
        except (OSError, ValueError):
            pass  # the pipe broke: the window went away (closed by its owner, or by close())
        finally:
            self._ready.set()
            for pipe in (process.stdin, process.stdout):
                try:
                    pipe.close()
                except OSError:
                    pass


def _reap(process: subprocess.Popen) -> None:
    try:
        process.wait(CLOSE_SECONDS)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(CLOSE_SECONDS)


# --- The window (its own process) -------------------------------------------------------------------------


# The window's look: a dark card with round keys, like a phone's keypad.
BACKGROUND, KEY, KEY_HOVER, KEY_DOWN = "#14161b", "#252a33", "#313744", "#3d4555"
TEXT, MUTED, ACCENT, ACCENT_HOVER = "#f3f5f9", "#98a1b1", "#4f8cff", "#6b9fff"
SUCCESS, DANGER, DOT_EMPTY = "#3ecf8e", "#ff6b6b", "#3a404c"
FONT = "Segoe UI"


def run_window(language: str, title: str, purpose: str, room: str, seconds: float) -> None:
    import tkinter as tk

    if sys.platform == "win32":
        import ctypes

        ctypes.windll.shcore.SetProcessDpiAwareness(1)  # sharp text on a scaled screen, instead of a blurry bitmap
    texts = TEXTS.get(language, TEXTS["en"])
    root = tk.Tk()
    scale = root.winfo_fpixels("1i") / 96.0

    def px(value: float) -> int:
        return round(value * scale)

    root.title(title)
    root.configure(bg=BACKGROUND)
    root.resizable(False, False)
    root.attributes("-topmost", True)
    replies: "queue.Queue[Optional[Dict[str, Any]]]" = queue.Queue()

    def read_replies() -> None:
        for line in sys.stdin:
            try:
                replies.put(json.loads(line))
            except ValueError:
                continue
        replies.put(None)  # the bridge closed the pipe

    threading.Thread(target=read_replies, daemon=True).start()
    card = tk.Frame(root, bg=BACKGROUND, padx=px(28), pady=px(22))
    card.pack()
    tk.Label(card, text=title, bg=BACKGROUND, fg=TEXT, font=(FONT, 15, "bold")).pack()
    tk.Label(card, text=texts[purpose].format(room=room), bg=BACKGROUND, fg=MUTED, font=(FONT, 9)).pack()
    status = tk.Label(card, text=texts["prompt"], bg=BACKGROUND, fg=MUTED, font=(FONT, 10), wraplength=px(250))
    status.pack(pady=(px(4), px(10)))
    value = tk.StringVar()
    dots = tk.Canvas(card, width=px(250), height=px(26), bg=BACKGROUND, highlightthickness=0)
    dots.pack(pady=(0, px(14)))
    diameter, gap = px(66), px(16)
    keys = tk.Canvas(card, width=3 * diameter + 2 * gap, height=4 * diameter + 3 * gap, bg=BACKGROUND, highlightthickness=0)
    keys.pack()
    tk.Label(card, text=texts["type_below"], bg=BACKGROUND, fg=MUTED, font=(FONT, 9)).pack(pady=(px(16), px(4)))
    digits_only = (root.register(lambda wanted: re.fullmatch(f"[0-9]{{0,{pin.MAX_DIGITS}}}", wanted) is not None), "%P")
    field = tk.Entry(
        card,
        textvariable=value,
        show="•",
        justify="center",
        font=(FONT, 14),
        width=12,
        bg=KEY,
        fg=TEXT,
        insertbackground=TEXT,
        disabledbackground=KEY,
        relief="flat",
        highlightthickness=px(1),
        highlightbackground=KEY,
        highlightcolor=ACCENT,
        validate="key",
        validatecommand=digits_only,
    )
    field.pack(ipady=px(6))
    state = {"busy": False}

    def draw_dots(*_args: Any) -> None:
        dots.delete("all")
        typed = len(value.get())
        slots = max(pin.MIN_DIGITS, typed)
        size, space = px(12), px(10)
        left = (int(dots["width"]) - (slots * size + (slots - 1) * space)) // 2
        for index in range(slots):
            x = left + index * (size + space)
            fill = TEXT if index < typed else DOT_EMPTY
            dots.create_oval(x, px(7), x + size, px(7) + size, fill=fill, outline=fill)

    def say(text: str, color: str) -> None:
        status.configure(text=text, fg=color)

    home: Dict[str, Any] = {}

    def shake(step: int = 0) -> None:
        """A wrong PIN: the window shakes its head."""
        if step == 0:
            home["at"] = (root.winfo_x(), root.winfo_y())
        x, y = home["at"]
        offsets = (12, -12, 9, -9, 5, -5, 0)
        root.geometry(f"+{x + px(offsets[step])}+{y}")
        if step + 1 < len(offsets):
            root.after(35, shake, step + 1)

    def press(digit: str) -> None:
        if not state["busy"] and len(value.get()) < pin.MAX_DIGITS:
            value.set(value.get() + digit)

    def delete() -> None:
        if not state["busy"]:
            value.set(value.get()[:-1])

    def submit(_event: Any = None) -> None:
        typed = value.get()
        if state["busy"] or not typed:
            return
        if len(typed) < pin.MIN_DIGITS:
            say(reply_text(language, {"result": "invalid"}), DANGER)
            shake()
            return
        value.set("")
        state["busy"] = True
        field.configure(state="disabled")
        say(texts["checking"], MUTED)
        print(json.dumps({"pin": typed}), flush=True)

    def poll() -> None:
        try:
            reply = replies.get_nowait()
        except queue.Empty:
            root.after(100, poll)
            return
        if reply is None:
            root.destroy()
            return
        result = reply.get("result")
        say(reply_text(language, reply), SUCCESS if result == "accepted" else DANGER)
        if result in FINAL_RESULTS:
            root.after(1200 if result == "accepted" else 4000, root.destroy)
            return
        shake()
        state["busy"] = False
        field.configure(state="normal")
        field.focus_set()
        root.after(100, poll)

    def key(label: str, row: int, column: int, action: Callable[[], None]) -> None:
        accent = label == "✓"
        fill, hover = (ACCENT, ACCENT_HOVER) if accent else (KEY, KEY_HOVER)
        tag = f"key{row}{column}"
        x, y = column * (diameter + gap), row * (diameter + gap)
        keys.create_oval(x, y, x + diameter, y + diameter, fill=fill, outline=fill, tags=(tag, f"{tag}-disc"))
        keys.create_text(
            x + diameter / 2, y + diameter / 2, text=label, fill=TEXT, font=(FONT, 13 if label == "⌫" else 18), tags=tag
        )

        def paint(color: str) -> None:
            keys.itemconfigure(f"{tag}-disc", fill=color, outline=color)

        keys.tag_bind(tag, "<Enter>", lambda _event: paint(hover))
        keys.tag_bind(tag, "<Leave>", lambda _event: paint(fill))
        keys.tag_bind(tag, "<ButtonPress-1>", lambda _event: paint(KEY_DOWN if not accent else ACCENT))
        keys.tag_bind(tag, "<ButtonRelease-1>", lambda _event: (paint(hover), action()))

    labels = ["1", "2", "3", "4", "5", "6", "7", "8", "9", "⌫", "0", "✓"]
    for index, label in enumerate(labels):
        action = delete if label == "⌫" else submit if label == "✓" else (lambda digit=label: press(digit))
        key(label, index // 3, index % 3, action)
    value.trace_add("write", draw_dots)
    draw_dots()
    field.bind("<Return>", submit)
    field.bind("<KP_Enter>", submit)
    root.bind("<Escape>", lambda _event: root.destroy())
    root.after(int(seconds * 1000), root.destroy)
    root.after(100, poll)
    # In the middle of the screen, above everything else.
    root.update_idletasks()
    left = (root.winfo_screenwidth() - root.winfo_width()) // 2
    top = (root.winfo_screenheight() - root.winfo_height()) // 3
    root.geometry(f"+{left}+{top}")
    root.lift()
    field.focus_force()
    print(json.dumps({"ready": True}), flush=True)
    root.mainloop()


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="The PIN keypad window (opened by the bridge).")
    parser.add_argument("--language", default="en")
    parser.add_argument("--title", default="PIN")
    parser.add_argument("--purpose", choices=PURPOSES, default="conversation")
    parser.add_argument("--room", default="")
    parser.add_argument("--seconds", type=float, default=PAD_SECONDS)
    parser.add_argument("--command", default=launcher.DEFAULT, help="The command the owner types (the unlock hint).")
    args = parser.parse_args(argv)
    launcher.use(args.command)
    run_window(args.language, args.title, args.purpose, args.room, args.seconds)


if __name__ == "__main__":
    main()
