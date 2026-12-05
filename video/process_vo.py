"""Process the voiceover recordings (video/vo/vo_0N.wav) or synthesise missing lines. See video/vo.py."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from video.vo import process  # noqa: E402

if __name__ == "__main__":
    process()
