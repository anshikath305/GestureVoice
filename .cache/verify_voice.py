"""Scratch check that voice feedback still works end-to-end after Fix 1."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from inference import AnnouncementGate, PredictionSmoother  # noqa: E402
from speech import Speaker  # noqa: E402


def main() -> int:
    speaker = Speaker(rate=190)
    print(f"[voice] backend={speaker._backend} available={speaker.available}")

    # Unchanged smoothing + gate: 9 confident frames of one letter -> stable + spoken.
    smoother = PredictionSmoother(window=12, min_votes=9, min_confidence=0.70)
    gate = AnnouncementGate(cooldown_seconds=1.8)
    stable = None
    now = 1000.0
    for i in range(9):
        stable = smoother.update("A", 0.9)
        now += 1 / 15
    should = gate.should_announce(stable, now, min_confidence=0.70,
                                  confidence=smoother.stable_confidence)
    print(f"[voice] 9 x 0.90 'A' -> stable={stable} gate={should}")

    queued = speaker.say(stable) if should else False
    if queued:
        gate.mark_spoken(stable, now)
    speaker.message_queue.join()
    speaker.stop()
    print(f"[voice] queued={queued} (letter spoken aloud)")
    return 0 if (stable == "A" and should and queued and speaker.available) else 1


if __name__ == "__main__":
    raise SystemExit(main())
