"""Exercise the built quickstart and smoke script without real credentials, Docker or models."""

import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import subprocess
import tempfile
from threading import Thread
import unittest


ROOT = Path(__file__).resolve().parents[2]
QUICKSTART = [str(ROOT / ".build/debug/mere.run"), "open-webui", "quickstart"]
SMOKE = [str(ROOT / "scripts/smoke-open-webui.sh")]
KEY = "test-api-canary"
PASSWORD = "test-password-canary"
TOKEN = "test-token-canary"
PROVIDER_KEYS = (
    "OPENAI_API_KEY", "OPENAI_API_KEYS", "RAG_OPENAI_API_KEY", "IMAGES_OPENAI_API_KEY",
    "IMAGES_EDIT_OPENAI_API_KEY", "AUDIO_TTS_OPENAI_API_KEY", "AUDIO_STT_OPENAI_API_KEY",
)
MODELS = ["text-chat-gemma4-12b", "vision-chat-gemma4-12b"]


class Service(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def respond(self, body, status=200, location=None):
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        if location:
            self.send_header("Location", location)
        self.end_headers()
        self.wfile.write(json.dumps(body).encode())

    def do_GET(self):
        self.server.requests.append((self.path, self.headers.get("Authorization"), None))
        if self.path == "/api/config":
            return self.respond({"features": {"auth": self.server.auth}})
        if self.path in ("/v1/models", "/api/models"):
            return self.respond({"data": [{"id": model} for model in MODELS]})
        self.respond({}, 200 if self.path == "/health" else 404)

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.requests.append((self.path, self.headers.get("Authorization"), body))
        if self.path == "/api/v1/auths/signin":
            if self.server.redirect:
                return self.respond({}, 307, "/do-not-follow")
            return self.respond({"token": TOKEN})
        if self.server.reject:
            # A service can echo a configuration payload or bearer token on failure.
            return self.respond([body, self.headers.get("Authorization")], 400)
        self.respond({})


class OpenWebUITests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.env = {
            "HOME": str(self.root),
            "TMPDIR": str(self.root),
            "PATH": str(self.root) + os.pathsep + os.environ["PATH"],
            "MERERUN_API_KEY": KEY,
            "MERERUN_OPEN_WEBUI_ADMIN_PASSWORD": PASSWORD,
            "NO_PROXY": "127.0.0.1",
        }

    def start_service(self):
        server = ThreadingHTTPServer(("127.0.0.1", 0), Service)
        server.requests = []
        server.auth = True
        server.redirect = server.reject = False
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        Thread(target=server.serve_forever, args=(0.05,), daemon=True).start()
        return server

    def invoke(self, command, success=True):
        result = subprocess.run(command, env=self.env, cwd=self.root, text=True,
                                capture_output=True, timeout=30)
        output = result.stdout + result.stderr
        for value in (KEY, PASSWORD, TOKEN):
            self.assertNotIn(value, output)
        self.assertEqual(result.returncode == 0, success, output)
        return output

    def test_previews(self):
        self.assertIn("WEBUI_AUTH=True", self.invoke(QUICKSTART + ["--dry-run"]))
        self.assertIn("WEBUI_AUTH=True", self.invoke(QUICKSTART[:-1] + ["--dry-run"]))
        self.assertIn("WEBUI_AUTH=True", self.invoke(SMOKE + ["print-env"]))

    def test_docker_credentials_and_errors(self):
        # Check the environment at the actual process boundary. Never invoke a daemon.
        docker = self.root / "docker"
        docker.write_text("""#!/bin/bash
case "$1" in
  --version|ps) exit 0 ;;
  run)
    printf '%s\\n' "$@" > "$HOME/argv"
    printf '%s\\n' "$OPENAI_API_KEY" "$WEBUI_ADMIN_PASSWORD" >&2
    for name in """ + " ".join(PROVIDER_KEYS) + """; do
      [[ "${!name}" == test-api-canary ]] || exit 17
    done
    [[ "$WEBUI_ADMIN_PASSWORD" == test-password-canary &&
       -z "$MERERUN_API_KEY" && -z "$MERERUN_OPEN_WEBUI_ADMIN_PASSWORD" ]] && touch "$HOME/received"
    exit 17 ;;
  *) touch "$HOME/unexpected"; exit 1 ;;
esac
""")
        docker.chmod(0o700)
        for command in [QUICKSTART + ["--skip-server", "--skip-configure"], SMOKE + ["docker-run"]]:
            with self.subTest(command=command[0]):
                self.invoke(command, success=False)
                arguments = (self.root / "argv").read_text().splitlines()
                self.assertIn("127.0.0.1:3000:8080", arguments)
                self.assertIn("WEBUI_AUTH=True", arguments)
                self.assertIn("ENABLE_SIGNUP=False", arguments)
                for name in (*PROVIDER_KEYS, "WEBUI_ADMIN_PASSWORD"):
                    self.assertIn(name, arguments)
                    self.assertEqual(arguments[arguments.index(name) - 1], "-e")
                self.assertNotIn(KEY, " ".join(arguments))
                self.assertNotIn(PASSWORD, " ".join(arguments))
                self.assertTrue((self.root / "received").exists())
                (self.root / "received").unlink()
                (self.root / "argv").unlink()
        self.env["MERERUN_OPEN_WEBUI_ADMIN_PASSWORD"] = " ADMIN "
        self.env["MERERUN_OPENWEBUI_RESET"] = "1"
        self.invoke(QUICKSTART + ["--skip-server", "--reset"], success=False)
        self.invoke(SMOKE + ["docker-run"], success=False)
        self.assertFalse((self.root / "unexpected").exists())
        self.assertFalse((self.root / "argv").exists())

    def test_configuration(self):
        # Inspect the helper's real curl arguments without recording the payload.
        curl = self.root / "curl"
        curl.write_text(f"""#!/bin/bash
case "$*" in
  *{KEY}*|*{PASSWORD}*|*{TOKEN}*) touch "$HOME/credential-argument"; exit 1 ;;
esac
exec /usr/bin/curl "$@"
""")
        curl.chmod(0o700)
        api, ui = self.start_service(), self.start_service()
        self.env["MERERUN_OPEN_WEBUI_ADMIN_PASSWORD"] = f" {PASSWORD} "
        self.env["MERERUN_API_URL"] = f"http://127.0.0.1:{api.server_port}/v1"
        self.env["OPEN_WEBUI_URL"] = f"http://127.0.0.1:{ui.server_port}"
        configure = QUICKSTART + ["--skip-server", "--skip-docker", "--port", str(api.server_port),
                                  "--webui-port", str(ui.server_port), "--wait-seconds", "3"]
        for command in [configure, SMOKE + ["configure"]]:
            with self.subTest(command=command[0]):
                api.requests.clear()
                ui.requests.clear()
                self.invoke(command)
                self.assertIn(("/v1/models", f"Bearer {KEY}", None), api.requests)
                requests = {path: (header, data) for path, header, data in ui.requests}
                self.assertEqual(requests["/api/v1/auths/signin"][1]["password"], f" {PASSWORD} ")
                header, payload = requests["/openai/config/update"]
                self.assertEqual(header, f"Bearer {TOKEN}")
                self.assertEqual(payload["OPENAI_API_KEYS"], [KEY])
                ui.auth = False
                ui.requests.clear()
                self.invoke(command, success=False)
                self.assertFalse(any(body is not None for _, _, body in ui.requests))
                ui.auth = True

                ui.redirect = True
                self.invoke(command, success=False)
                self.assertNotIn("/do-not-follow", [path for path, _, _ in ui.requests])
                ui.redirect = False
                ui.reject = True
                self.assertIn("400", self.invoke(command, success=False))
                ui.reject = False
        self.assertFalse((self.root / "credential-argument").exists())
