"""The last step of a GitHub sign-in, carried through this machine.

After you confirm on GitHub, the contest's server asks github.com which account that was. Its
network does not always reach github.com; this machine's does (the CLI was installed from there).
So the server sends that one request, and receives the answer, through a connection opened here.
The bytes are encrypted between the server and github.com (TLS): they cannot be read or changed
here, and nothing but github.com is contacted, directly or through the proxy in HTTPS_PROXY.
"""

from __future__ import annotations

import base64
import http.client
import socket
import time
import urllib.request
from urllib.parse import unquote, urlsplit

GITHUB = ("github.com", 443)
TIMEOUT_S = 20.0
ATTEMPTS = 4
PAUSE_S = 1.5
LULL_S = 0.05


def _proxy() -> str | None:
    if urllib.request.proxy_bypass(GITHUB[0]):
        return None
    return urllib.request.getproxies().get("https") or urllib.request.getproxies().get("all")


def _connect() -> socket.socket:
    proxy = _proxy()
    if not proxy:
        return socket.create_connection(GITHUB, timeout=TIMEOUT_S)
    url = urlsplit(proxy if "://" in proxy else f"http://{proxy}")
    if url.scheme != "http":
        raise OSError(f"proxies of type {url.scheme} are not supported here; use an http proxy")
    headers = {}
    if url.username:
        login = f"{unquote(url.username)}:{unquote(url.password or '')}"
        headers["Proxy-Authorization"] = "Basic " + base64.b64encode(login.encode()).decode()
    conn = http.client.HTTPConnection(url.hostname, url.port or 80, timeout=TIMEOUT_S)
    conn.set_tunnel(*GITHUB, headers=headers)
    conn.connect()
    return conn.sock


def _receive(sock: socket.socket) -> bytes:
    """What GitHub sent: waits for the first bytes and takes those that follow right behind."""
    data = sock.recv(16384)
    sock.settimeout(LULL_S)
    try:
        while data and len(data) < 49152:
            more = sock.recv(16384)
            if not more:
                break  # closed; the next call reports it
            data += more
    except socket.timeout:
        pass
    finally:
        sock.settimeout(TIMEOUT_S)
    return data


def _carry(sock: socket.socket, client) -> dict:
    reply = client.post("/auth/exchange", json={"start": True})
    while "send" in reply:
        try:
            if reply["send"]:
                sock.sendall(base64.b64decode(reply["send"]))
            data = _receive(sock)
        except OSError:
            data = b""
        reply = client.post("/auth/exchange", json={"data": base64.b64encode(data).decode(), "closed": not data})
    return reply


def finish_signin(client) -> dict:
    """Carry the exchange. Returns the sign-in's outcome in the form of /auth/status."""
    for attempt in range(ATTEMPTS):
        if attempt:
            time.sleep(PAUSE_S)
        try:
            sock = _connect()
        except OSError as e:
            why = str(e)
            continue
        with sock:
            reply = _carry(sock, client)
        if "status" in reply:
            return reply
        why = reply.get("retry") or "unexpected answer from the server"
    outcome = client.post("/auth/exchange", json={"give_up": True})
    return {**outcome, "detail": f"{outcome.get('detail', 'the sign-in could not be finished')} ({why})"}
