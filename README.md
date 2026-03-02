# lockin

A focus monitor that uses your webcam to detect whether you're looking at the screen. If you look away for too long, an annoying video plays in an always-on-top window — and it won't stop until you look back and hold your gaze for a moment.

It works by running MediaPipe face landmark detection on each webcam frame to estimate your head pitch and yaw. A three-state machine (Focused → Grace → Distracted) controls when the video starts and stops, with configurable timers for the grace period and refocus hold time.

### Installation and running

```
cd ~
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python main.py
```
