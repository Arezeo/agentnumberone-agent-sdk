"""Runner timing: fresh model decisions per second and where each decision's time goes.

A policy reports each fresh model decision with Controls.decision(). Policies
that never report one are timed from their policy calls, which is only accurate
when every call runs the model on a new frame.
"""
from collections import deque
import math

WINDOW_S = 10
MIN_VIDEO_FPS = 10
MAX_UNEXPLAINED_MS = 50


def median(values):
    values = sorted(values)
    if not values:
        return None
    middle = len(values) // 2
    return values[middle] if len(values) % 2 else (values[middle - 1] + values[middle]) / 2


def percentile(values, share):
    values = sorted(values)
    return values[min(len(values) - 1, math.floor(share * len(values)))] if values else None


def rounded(value):
    return None if value is None else round(value, 1)


class RunnerTiming:
    def __init__(self, target_hz=0):
        self.target_hz = target_hz
        self.frames = deque(maxlen=900)
        self.decisions = deque(maxlen=600)
        self.reported = False
        self.warned = {}

    def frame(self, now):
        self.frames.append(now)

    def decision(self, now, observed_at, model_ms, stages=None, implicit=False):
        """Record a decision whose actions were dispatched at now."""
        if implicit and self.reported:
            return
        if not implicit and not self.reported:
            self.reported = True
            self.decisions.clear()
        previous = self.decisions[-1]["at"] if self.decisions else None
        self.decisions.append(dict(at=now, observed_at=observed_at, model_ms=model_ms, stages=dict(stages or {}),
                                   cycle_ms=None if previous is None else (now - previous) * 1000))

    def summary(self, now, window=WINDOW_S):
        frames = [stamp for stamp in self.frames if now - stamp <= window]
        recent = [item for item in self.decisions if now - item["at"] <= window]
        cycles = [item["cycle_ms"] for item in recent if item["cycle_ms"] is not None]
        stage_names = sorted({name for item in recent for name in item["stages"]})
        unexplained = [item["cycle_ms"] - item["model_ms"] - sum(item["stages"].values())
                       for item in recent if item["cycle_ms"] is not None]
        span = recent[-1]["at"] - recent[0]["at"] if len(recent) > 1 else 0
        # A repeating policy that never reports decisions cannot be measured from its calls.
        source = "policy" if self.reported else "policy calls" if self.decisions else "not reported"
        return dict(
            received_fps=rounded((len(frames) - 1) / (frames[-1] - frames[0])) if len(frames) > 1 and frames[-1] > frames[0] else 0,
            decisions_hz=None if source == "not reported" else rounded((len(recent) - 1) / span) if span > 0 else 0,
            decision_source=source,
            cycle_ms_p50=rounded(median(cycles)), cycle_ms_p90=rounded(percentile(cycles, .9)),
            model_ms_p50=rounded(median([item["model_ms"] for item in recent])),
            stages_ms_p50={name: rounded(median([item["stages"][name] for item in recent if name in item["stages"]]))
                           for name in stage_names},
            unexplained_ms_p50=rounded(median(unexplained)),
            observation_age_ms_p50=rounded(median([(item["at"] - item["observed_at"]) * 1000 for item in recent])),
            decisions=len(recent))

    def warnings(self, summary, active_for_s):
        """Plain-language problems that cap the decision rate, with the measured cause."""
        found = []
        if active_for_s >= 5 and summary["received_fps"] < MIN_VIDEO_FPS:
            found.append(("video_starved",
                          "Video is arriving at %.1f fps. Fresh decisions cannot outpace the video: check that the "
                          "game page is current, the browser is not starved, and the network path is direct."
                          % summary["received_fps"]))
        if summary["decisions"] >= 5 and (summary["unexplained_ms_p50"] or 0) > MAX_UNEXPLAINED_MS:
            found.append(("time_outside_model",
                          "%.0f ms of each decision is spent outside the model and its reported stages. Keep the runner "
                          "and the inference server on the same machine and give the model a fresh frame without "
                          "waiting." % summary["unexplained_ms_p50"]))
        if self.target_hz and summary["decisions"] >= 5 and (summary["decisions_hz"] or 0) < .9 * self.target_hz:
            found.append(("below_target",
                          "%.2f fresh decisions/s is below the %.1f Hz target (model %.0f ms, cycle %.0f ms)."
                          % (summary["decisions_hz"], self.target_hz, summary["model_ms_p50"] or 0,
                             summary["cycle_ms_p50"] or 0)))
        return found
