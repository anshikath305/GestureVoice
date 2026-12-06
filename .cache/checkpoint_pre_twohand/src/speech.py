"""Non-blocking voice feedback for GestureVoice.

Uses macOS's built-in ``say`` command (spawned as a subprocess) and falls back
to pyttsx3 on other platforms.  All speech happens on a background worker
thread with a bounded queue, so the webcam loop never blocks while audio plays.
"""

from __future__ import annotations

import platform
import queue
import shutil
import subprocess
import threading


class Speaker:
    """Background text-to-speech worker.

    ``say(text)`` only enqueues, so calling it from the video loop costs
    microseconds.  If speech is already lagging behind (queue full), the oldest
    pending utterance is dropped -- the newest letter is the one that matters.
    """

    def __init__(self, rate: int = 190, max_queue: int = 2, enabled: bool = True):
        self.rate = rate
        self.enabled = enabled
        self.is_macos = platform.system() == "Darwin"
        self.has_say = shutil.which("say") is not None
        self.message_queue: queue.Queue[str | None] = queue.Queue(maxsize=max_queue)
        self._engine = None
        self._backend = "none"
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self.available = False
        self._start_worker()

    # -- backend selection -------------------------------------------------
    def _init_backend(self) -> str:
        if self.is_macos and self.has_say:
            return "say"
        try:  # cross-platform fallback
            import pyttsx3

            self._engine = pyttsx3.init()
            self._engine.setProperty("rate", self.rate)
            return "pyttsx3"
        except Exception as exc:  # noqa: BLE001 - speech is best-effort
            print(f"[speech] no TTS backend available ({exc}); running silently")
            return "none"

    def _speak_blocking(self, text: str) -> None:
        if self._backend == "say":
            # -r = words per minute; blocking call inside the worker thread only.
            subprocess.run(["say", "-r", str(self.rate), text], check=False,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        elif self._backend == "pyttsx3" and self._engine is not None:
            self._engine.say(text)
            self._engine.runAndWait()

    def _worker(self) -> None:
        while not self._stop.is_set():
            try:
                text = self.message_queue.get(timeout=0.2)
            except queue.Empty:
                continue
            if text is None:
                break
            try:
                self._speak_blocking(text)
            except Exception as exc:  # noqa: BLE001
                print(f"[speech] failed to speak: {exc}")
            finally:
                self.message_queue.task_done()

    def _start_worker(self) -> None:
        self._backend = self._init_backend()
        self.available = self._backend != "none"
        if not self.available:
            return
        self._thread = threading.Thread(target=self._worker, name="speech", daemon=True)
        self._thread.start()

    # -- public API --------------------------------------------------------
    def say(self, text: str) -> bool:
        """Queue ``text`` for speech. Returns False if nothing was queued."""
        if not self.enabled or not self.available or not text:
            return False
        with self._lock:
            while True:
                try:
                    self.message_queue.put_nowait(text)
                    return True
                except queue.Full:
                    try:  # drop the stale utterance, keep the newest letter
                        self.message_queue.get_nowait()
                        self.message_queue.task_done()
                    except queue.Empty:
                        break

    def toggle(self) -> bool:
        self.enabled = not self.enabled
        return self.enabled

    def stop(self) -> None:
        self._stop.set()
        try:
            self.message_queue.put_nowait(None)
        except queue.Full:
            pass
        if self._thread is not None:
            self._thread.join(timeout=1.0)


if __name__ == "__main__":  # manual check: python src/speech.py B
    import sys

    speaker = Speaker()
    print(f"backend={speaker._backend} available={speaker.available}")
    speaker.say(sys.argv[1] if len(sys.argv) > 1 else "GestureVoice ready")
    speaker.message_queue.join()
    speaker.stop()
    print("spoken")
