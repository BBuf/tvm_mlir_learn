"""Read local video frames, timing each successful decode."""
from time import perf_counter


def frames_from_video(path, open_capture):
    cap = open_capture(str(path))
    try:
        if not cap.isOpened():
            raise OSError(f"Cannot open video {path}")
        count = 0
        while True:
            start = perf_counter()
            ok, frame = cap.read()
            elapsed = perf_counter() - start
            if not ok:
                if count == 0:
                    raise ValueError(f"No decodable frames in {path}")
                return
            count += 1
            yield frame, elapsed
    finally:
        cap.release()
