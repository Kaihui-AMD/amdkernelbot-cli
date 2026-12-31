import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from akb_cli.precheck import check_local  # noqa: E402
from akb_cli.render import leaderboard_report, problem_report, result_report, status_line  # noqa: E402

GOOD = b"from task import input_t\n\ndef custom_kernel(data):\n    x, out = data\n    return out.copy_(x)\n"


def test_local_check():
    assert check_local(GOOD).ok
    assert check_local(b"").reason == "empty_submission"
    assert check_local(GOOD, max_bytes=10).reason == "submission_too_large"
    assert check_local(b"a\x00b").reason == "binary_submission"
    assert check_local(b"\xff\xfe").reason == "not_utf8"
    s = check_local(b"import torch\ns = torch.cuda.Stream()\ndef custom_kernel(d):\n    return d\n")
    assert s.reason == "forbidden_word" and "default stream" in s.message
    assert check_local(b"def custom_kernel(:\n").reason == "syntax_error"
    assert check_local(b"def kernel(data):\n    return data\n").reason == "missing_custom_kernel"
    assert check_local(b"try:\n    from fast import custom_kernel\nexcept ImportError:\n"
                       b"    def custom_kernel(data):\n        return data\n").ok
    assert check_local(b"def custom_kernel(d):\n    return d  # STREAM\n", forbidden=["nothing"]).ok


def test_the_example_is_accepted():
    check = check_local((HERE.parent / "examples" / "submission.py").read_bytes())
    assert check.ok, check.message


CASES = [{"spec": f"size: {n}; seed: {i}", "status": "pass", "runs": 50, "mean": m, "std": 5.0, "err": 1.0,
          "best": m - 10, "worst": m + 10} for i, (n, m) in enumerate([(1048576, 12500.0), (16777216, 160000.0)])]

RESULT = {
    "id": 5, "problem": "akb-identity", "version": "v1", "mode": "leaderboard", "status": "succeeded",
    "reason": "ok", "message": None,
    "result": {"outcome": "succeeded", "passed": True, "reason": "ok", "message": None,
               "score": {"value": 44.72e-6, "unit": "s", "ranking_by": "geom", "phase": "leaderboard"},
               "environment": {"gpu_name": "AMD Radeon Pro W7900D", "gpu_arch": "gfx1100"},
               "gates": [{"name": "submission", "passed": True},
                         {"name": "compile", "passed": True, "duration_s": 2.4, "stdout": "", "stderr": ""}],
               "phases": [{"name": "test", "secret": False, "passed": True, "status": "ok", "check": "pass",
                           "cases": [{"spec": "size: 1; seed: 4242", "status": "pass"}], "duration_s": 3.0,
                           "stdout": "debug print\n", "stderr": ""},
                          {"name": "leaderboard", "secret": False, "passed": True, "status": "ok", "check": "pass",
                           "cases": CASES, "duration_s": 6.0},
                          {"name": "test", "secret": True, "passed": True},
                          {"name": "leaderboard", "secret": True, "passed": True}]}}


def flat(text: str) -> str:
    return " ".join(text.split())


def test_result_report():
    text = flat(result_report(RESULT))
    assert "compile passed" in text and "size: 1; seed: 4242 pass" in text
    assert "12.500 us +- 0.001 (50 runs, best 12.490)" in text
    assert "secret test passed" in text and "secret leaderboard passed" in text
    assert "score 44.720 us (geometric mean of the benchmark means, lower is better)" in text
    assert "debug print" in text and "ran on AMD Radeon Pro W7900D (gfx1100)" in text


def test_failures_are_explained():
    failed = {**RESULT, "status": "failed", "reason": "test_failed",
              "result": {**RESULT["result"], "passed": False, "outcome": "failed", "score": None,
                         "message": "size: 127; seed: 5236: mismatch found!",
                         "phases": [{"name": "test", "secret": False, "passed": False, "status": "ok",
                                     "check": "fail", "cases": [{"spec": "size: 127; seed: 5236", "status": "fail",
                                                                 "error": "mismatch found!\n" + "line\n" * 50}]}]}}
    text = flat(result_report(failed))
    assert "test FAILED" in text and "size: 127; seed: 5236 FAIL" in text and "lines omitted" in text
    assert "lines omitted" not in result_report(failed, full=True)
    compile_failed = {**RESULT, "status": "failed", "result": {
        **RESULT["result"], "passed": False, "phases": [], "score": None, "message": "error: no member",
        "gates": [{"name": "submission", "passed": True},
                  {"name": "compile", "passed": False, "reason": "compile_failed", "stderr": "error: no member\n"}]}}
    text = flat(result_report(compile_failed))
    assert "compile FAILED (compile_failed)" in text and "error: no member" in text
    secret = {**RESULT, "status": "failed", "result": {**RESULT["result"], "passed": False,
                                                       "phases": [{"name": "test", "secret": True, "passed": False}]}}
    assert "secret test FAILED" in flat(result_report(secret))


def test_disqualified_marks():
    sub = {**RESULT, "disqualified_at": "2026-12-20T08:00:00+00:00", "disqualified_reason": "times a side stream"}
    assert "disqualified by the organizers: times a side stream (not on the leaderboard)" in result_report(sub)
    assert status_line(sub) == "submission 5 [leaderboard] evaluated (disqualified)"
    assert "disqualified" not in result_report(RESULT) and "disqualified" not in status_line(RESULT)


def test_leaderboard_report():
    board = {"problem": "akb-identity", "version": "v1", "ranking_by": "geom",
             "benchmarks": [{"spec": c["spec"]} for c in CASES],
             "entries": [{"rank": 1, "user": "alice", "score": 44.72e-6, "cases": CASES}]}
    text = leaderboard_report(board)
    assert "geometric mean" in text and "alice" in text and "44.720" in text and "160.000" in text
    assert "b2 = size: 16777216; seed: 1" in text
    assert "no ranked submissions" in leaderboard_report({**board, "entries": []})


def test_problem_report():
    p = {"ref": "akb-identity@v1", "deadline": None, "gpu_type": "W7900D", "gpu_arch": "gfx1100", "image": "img",
         "ranking_by": "last", "max_submission_bytes": 1048576, "forbidden": ["stream"],
         "timeouts": {"compile": 300, "test": 120, "benchmark": 180, "ranked": 240},
         "timing": {"leaderboard": {"max_repeats": 100, "max_time_s": 30.0}, "flush_mib": 512},
         "templates": {"PyTorch": "template_torch.py"}, "tests": ["size: 1; seed: 4242"],
         "benchmarks": [{"spec": "size: 1024; seed: 1", "reference_mean_ns": 4200.0}], "description": "Copy a vector."}
    text = problem_report(p)
    assert "mean time of the last benchmark" in text and "must not contain: stream" in text
    assert "size: 1024; seed: 1   reference 4.200 us" in text and "PyTorch (template_torch.py)" in text
