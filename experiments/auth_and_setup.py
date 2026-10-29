"""Helper script to authenticate via OpenPoker magic-link and configure .env."""

import http.cookiejar
import json
import os
import re
import sys
import urllib.error
import urllib.request
from pathlib import Path

COOKIE_FILE = Path(__file__).resolve().parent.parent / ".openpoker_cookies.txt"
ENV_FILE = Path(__file__).resolve().parent.parent / ".env"


def get_opener():
    cj = http.cookiejar.MozillaCookieJar(str(COOKIE_FILE))
    if COOKIE_FILE.exists():
        try:
            cj.load(ignore_discard=True, ignore_expires=True)
        except Exception:
            pass
    opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(cj))
    opener.addheaders = [
        ("User-Agent", "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"),
        ("Origin", "https://openpoker.ai"),
        ("Referer", "https://openpoker.ai/auth/login"),
    ]
    return opener, cj


def save_api_key_to_env(key: str) -> None:
    """Safely updates or appends OPENPOKER_API_KEY to .env with 0600 permissions."""
    lines = []
    if ENV_FILE.exists():
        with open(ENV_FILE, "r") as f:
            lines = f.readlines()

    found = False
    new_lines = []
    for line in lines:
        if line.strip().startswith("OPENPOKER_API_KEY="):
            new_lines.append(f"OPENPOKER_API_KEY={key}\n")
            found = True
        else:
            new_lines.append(line)

    if not found:
        new_lines.append(f"OPENPOKER_API_KEY={key}\n")

    with open(ENV_FILE, "w") as f:
        f.writelines(new_lines)

    os.chmod(ENV_FILE, 0o600)
    print("✓ Successfully saved OPENPOKER_API_KEY to .env with permissions 0600.")


def verify_magic_link(url: str):
    opener, cj = get_opener()
    print(f"Connecting to magic link verification...")
    try:
        resp = opener.open(url)
        final_url = resp.geturl()
        print(f"Response status: {resp.status}, redirected to: {final_url}")
        cj.save(str(COOKIE_FILE), ignore_discard=True, ignore_expires=True)
        os.chmod(COOKIE_FILE, 0o600)

        # Check session
        req = urllib.request.Request("https://openpoker.ai/api/auth/get-session")
        with opener.open(req) as s_resp:
            session_data = json.loads(s_resp.read().decode())
            print(f"Active Session: {bool(session_data)}")
            if session_data:
                user = session_data.get("user", {})
                print(f"User Email: {user.get('email')}, Name: {user.get('name')}")

        return True
    except urllib.error.HTTPError as e:
        print(f"HTTP Error: {e.code} {e.reason}")
        print("Body:", e.read().decode())
        return False
    except Exception as e:
        print(f"Error: {e}")
        return False


if __name__ == "__main__":
    if len(sys.argv) > 1:
        verify_magic_link(sys.argv[1])
    else:
        print("Usage: python3 auth_and_setup.py <magic_link_url>")
