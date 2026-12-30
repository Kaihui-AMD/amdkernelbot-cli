"""akb: submit GPU kernels to amdkernelbot and follow their evaluation.

  akb register github [--api URL] [--no-browser]
  akb reregister github [--api URL] [--no-browser]
  akb whoami
  akb problems [NAME]
  akb files NAME [-o DIR]
  akb template NAME [--lang PyTorch|Triton|HIP] [-o FILE]
  akb submit FILE [--problem NAME] [--mode test|benchmark|leaderboard] [--no-wait]
  akb status ID [--wait] [--full]
  akb list [--problem NAME]
  akb code ID [-o FILE]
  akb cancel ID
  akb leaderboard [NAME]
"""

from __future__ import annotations

import argparse
import functools
import json
import os
import re
import sys
import time
import webbrowser
from pathlib import Path

from akb_cli import __version__
from akb_cli.client import ApiError, Client, config_path, load_config, save_config
from akb_cli.precheck import DEFAULT_FORBIDDEN, check_local
from akb_cli.relay import finish_signin
from akb_cli.render import TERMINAL, leaderboard_report, problem_report, result_report, status_line

POLL_S = 10
SIGNIN_POLL_S = 2
MODES = ("test", "benchmark", "leaderboard")


def _default_problem(client: Client, name: str | None, how: str = "pass --problem NAME") -> str:
    if name:
        return name
    probs = client.get("/problems")
    if len(probs) == 1:
        return probs[0]["name"]
    if not probs:
        raise SystemExit("no problem is open")
    raise SystemExit(f"several problems are open ({', '.join(p['name'] for p in probs)}); {how}")


def _open_browser(url: str) -> bool:
    # Without a display, webbrowser falls back to console browsers that take over the terminal.
    if not (sys.platform in ("darwin", "win32") or os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
        return False
    try:
        return webbrowser.open(url, new=2)
    except webbrowser.Error:
        return False


def cmd_register(args, reset: bool = False) -> int:
    """popcorn-cli's register / reregister: the token is saved right away and becomes valid once
    the GitHub sign-in in the browser completes. Where the server asks for it (`relay`), this
    process carries the last step (relay.py); otherwise waiting here only reports how it ended."""
    client = Client(api_url=args.api, token="")
    init = client.get("/auth/init", params={"provider": args.provider, "reset": str(reset).lower(), "relay": "true"})
    previous = load_config()
    cfg = {**previous, "api_url": client.api, "token": init["token"]}
    cfg.pop("name", None)
    save_config(cfg)
    print(f"Open this URL to sign in with GitHub:\n\n  {init['authorize_url']}\n")
    if not args.no_browser and _open_browser(init["authorize_url"]):
        print("Opened it in your browser; finish the sign-in there.")
    print(f"waiting for the sign-in (the link is valid for {init['expires_in'] // 60} minutes) ...")
    status = Client(api_url=client.api, token=init["token"])
    try:
        while True:
            res = status.get("/auth/status")
            if res["status"] == "exchange":
                print("confirmed on GitHub; finishing the sign-in ...")
                res = finish_signin(status)
            if res["status"] == "ok":
                cfg["name"] = res["name"]
                save_config(cfg)
                done = "signed in again as" if reset else "registered as"
                note = "; the previous token of this account no longer works" if reset else ""
                print(f"{done} {res['name']} (GitHub {res['github_login']}); token saved to {config_path()}{note}")
                return 0
            if res["status"] == "failed":
                save_config(previous)
                print(f"sign-in failed: {res['detail']}")
                return 1
            time.sleep(SIGNIN_POLL_S)
    except KeyboardInterrupt:
        if init.get("relay"):
            save_config(previous)
            print(f"\nstopped; this sign-in is not finished. Run `akb {args.cmd} {args.provider}` to start a new one")
        else:
            print(f"\nstopped waiting; the token in {config_path()} starts working once you finish the sign-in")
        return 130
    except ApiError:
        if init.get("relay"):  # nobody else finishes this sign-in
            save_config(previous)
        raise


def cmd_whoami(args) -> int:
    me = Client().get("/me")
    github = f" (GitHub {me['github_login']})" if me.get("github_login") else ""
    print(f"{me['name']}{github}, registered {me['created_at'][:19]}")
    return 0


def cmd_problems(args) -> int:
    client = Client()
    if args.name:
        p = client.get(f"/problems/{args.name}")
        print(json.dumps(p, indent=2) if args.json else problem_report(p))
        return 0
    for p in client.get("/problems"):
        print(f"{p['ref']:<40} deadline {p['deadline']}  {len(p['tests'])} tests, {len(p['benchmarks'])} benchmarks, "
              f"ranked by {p['ranking_by']}")
    return 0


def cmd_files(args) -> int:
    """Download what a problem's evaluation uses besides the submission (reference.py with
    generate_input and check_implementation, task.py, utils.py) and its templates."""
    body = Client().get(f"/problems/{args.name}/files")
    out = Path(args.output or args.name)
    out.mkdir(parents=True, exist_ok=True)
    for name, content in sorted(body["files"].items()):
        if Path(name).name != name:
            continue
        (out / name).write_text(content)
        print(f"wrote {out / name}")
    print(f"{body['ref']}: templates {', '.join(f'{lang} ({f})' for lang, f in body['templates'].items())}")
    return 0


def cmd_template(args) -> int:
    body = Client().get(f"/problems/{args.name}/files")
    templates = body["templates"]
    lang = args.lang or ("PyTorch" if "PyTorch" in templates else next(iter(templates), None))
    match = next((k for k in templates if k.lower() == (lang or "").lower()), None)
    if match is None:
        print(f"{body['ref']} has no {lang} template; available: {', '.join(templates) or 'none'}", file=sys.stderr)
        return 2
    out = Path(args.output or "submission.py")
    if out.exists() and not args.force:
        print(f"{out} exists; pass --force to overwrite it or -o to write elsewhere", file=sys.stderr)
        return 2
    out.write_text(body["files"][templates[match]])
    print(f"wrote the {match} template of {body['ref']} to {out}")
    return 0


def _wait(client: Client, sid: int) -> dict:
    last = None
    while True:
        sub = client.get(f"/user/submissions/{sid}")
        line = status_line(sub)
        if line != last:
            print(f"[{time.strftime('%H:%M:%S')}] {line}")
            last = line
        if sub["status"] in TERMINAL:
            return sub
        time.sleep(POLL_S)


def _exit_code(sub: dict) -> int:
    if sub["status"] != "succeeded":
        return 1
    res = sub.get("result") or {}
    return 0 if res.get("passed") else 1


def cmd_submit(args) -> int:
    client = Client()
    problem = _default_problem(client, args.problem)
    info = client.get(f"/problems/{problem}")
    path = Path(args.file)
    data = path.read_bytes()
    check = check_local(data, info.get("max_submission_bytes", 1048576), info.get("forbidden", DEFAULT_FORBIDDEN))
    if not check.ok:
        print(f"local pre-check failed ({check.reason}): {check.message}")
        return 2
    sub = client.post(f"/submissions/{problem}/{args.mode}", files={"file": (path.name, data, "text/x-python")})
    print(f"submitted {path.name} to {problem}@{sub['version']} ({args.mode}) as submission {sub['id']}")
    if args.no_wait:
        print(status_line(sub))
        return 0
    sub = _wait(client, sub["id"])
    print(result_report(sub, full=args.full))
    return _exit_code(sub)


def cmd_status(args) -> int:
    client = Client()
    sub = _wait(client, args.id) if args.wait else client.get(f"/user/submissions/{args.id}")
    print(json.dumps(sub, indent=2) if args.json else result_report(sub, full=args.full) if sub["status"] in TERMINAL
          else status_line(sub))
    return _exit_code(sub) if sub["status"] in TERMINAL else 0


def cmd_list(args) -> int:
    client = Client()
    params = {"limit": args.limit}
    if args.problem:
        params["problem"] = args.problem
    for s in client.get("/user/submissions", params=params):
        score = f"{s['score'] * 1e6:.3f} us" if s.get("score") is not None else "-"
        mark = "  disqualified" if s.get("disqualified_at") else ""
        print(f"{s['id']:>6}  {s['created_at'][:19]}  {s['problem']:<20} {s['mode']:<11} {s['status']:<10} "
              f"{str(s.get('reason')):<16} score {score:<14} passed={s.get('passed')}{mark}")
    return 0


def cmd_code(args) -> int:
    """Download the archived code of one of your submissions."""
    data, headers = Client().bytes(f"/user/submissions/{args.id}/code")
    sha = headers.get("X-Code-Sha256") or headers.get("x-code-sha256")
    if args.output:
        out = Path(args.output)
    else:
        disposition = headers.get("Content-Disposition") or headers.get("content-disposition") or ""
        m = re.search(r'filename="([^"]+)"', disposition) or re.search(r"filename=([^;]+)", disposition)
        base = Path(m.group(1).strip()).name if m else "submission.py"
        out = Path(base)
        if out.exists():
            out = Path(f"{args.id}-{base}")
    out.write_bytes(data)
    print(f"wrote {out} ({len(data)} bytes)" + (f"  sha256={sha}" if sha else ""))
    return 0


def cmd_cancel(args) -> int:
    sub = Client().post(f"/user/submissions/{args.id}/cancel")
    print(status_line(sub) + ("  (cancel requested)" if sub.get("cancel_requested") else ""))
    return 0


def cmd_leaderboard(args) -> int:
    client = Client()
    board = client.get(f"/leaderboard/{_default_problem(client, args.name, 'name one: akb leaderboard NAME')}")
    print(json.dumps(board, indent=2) if args.json else leaderboard_report(board))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="akb", description="Submit GPU kernels to amdkernelbot.")
    parser.add_argument("--version", action="version", version=f"akb {__version__}")
    sub = parser.add_subparsers(dest="cmd", required=True)

    for name, reset, text in (("register", False, "register with your GitHub account and store the token"),
                              ("reregister", True, "sign in again with GitHub: a new token for your account")):
        p = sub.add_parser(name, help=text)
        p.add_argument("provider", choices=["github"])
        p.add_argument("--api", help="API URL (default: $AKB_API_URL, the saved config, or the contest's entry)")
        p.add_argument("--no-browser", action="store_true", help="only print the sign-in link, do not open a browser")
        p.set_defaults(func=functools.partial(cmd_register, reset=reset))

    p = sub.add_parser("whoami", help="show the account of the saved token")
    p.set_defaults(func=cmd_whoami)

    p = sub.add_parser("problems", help="list open problems or show one")
    p.add_argument("name", nargs="?")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_problems)

    p = sub.add_parser("files", help="download a problem's reference, task and utility files and its templates")
    p.add_argument("name")
    p.add_argument("-o", "--output", help="directory (default: ./NAME)")
    p.set_defaults(func=cmd_files)

    p = sub.add_parser("template", help="write a submission template")
    p.add_argument("name")
    p.add_argument("--lang", help="PyTorch, Triton or HIP (default: PyTorch)")
    p.add_argument("-o", "--output", help="file to write (default: submission.py)")
    p.add_argument("--force", action="store_true", help="overwrite an existing file")
    p.set_defaults(func=cmd_template)

    p = sub.add_parser("submit", help="submit a file")
    p.add_argument("file")
    p.add_argument("--problem")
    p.add_argument("--mode", choices=MODES, default="test",
                   help="test: correctness only; benchmark: timings, not ranked; leaderboard: a ranked run "
                        "(default: test)")
    p.add_argument("--no-wait", action="store_true")
    p.add_argument("--full", action="store_true", help="do not shorten errors and output")
    p.set_defaults(func=cmd_submit)

    p = sub.add_parser("status", help="show a submission")
    p.add_argument("id", type=int)
    p.add_argument("--wait", action="store_true")
    p.add_argument("--json", action="store_true")
    p.add_argument("--full", action="store_true", help="do not shorten errors and output")
    p.set_defaults(func=cmd_status)

    p = sub.add_parser("list", help="list your submissions")
    p.add_argument("--problem")
    p.add_argument("--limit", type=int, default=20)
    p.set_defaults(func=cmd_list)

    p = sub.add_parser("code", help="download the archived code of a submission")
    p.add_argument("id", type=int)
    p.add_argument("-o", "--output", help="output path (default: the original file name)")
    p.set_defaults(func=cmd_code)

    p = sub.add_parser("cancel", help="cancel a submission")
    p.add_argument("id", type=int)
    p.set_defaults(func=cmd_cancel)

    p = sub.add_parser("leaderboard", help="show the leaderboard")
    p.add_argument("name", nargs="?")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_leaderboard)

    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except ApiError as e:
        print(f"error: {e.detail}" + (f" ({e.reason})" if e.reason else ""), file=sys.stderr)
        return 3
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    sys.exit(main())
