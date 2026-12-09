from agentic_ml.harness.replay import timeless


def test_a_comparison_leaves_out_what_is_measured_live() -> None:
    best = [{"cv_mean": 0.9, "seconds": 0.8}]
    call = {"tool": "tune", "seconds": 4.2, "elapsed": 31.0, "arguments": {"time_limit_seconds": 9},
            "result": {"trials": 5, "seconds_left": 869, "best": best}}  # fmt: skip
    assert timeless(call) == {"tool": "tune", "arguments": {},
                              "result": {"trials": 5, "best": [{"cv_mean": 0.9}]}}  # fmt: skip
    assert timeless({"estimate": 0.9, "peak_memory_mb": 812.0}) == {"estimate": 0.9}
