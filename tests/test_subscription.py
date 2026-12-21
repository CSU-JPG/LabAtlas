"""Offline fake-device auth tests; no real auth or provider I/O."""
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from simbench.harbor.subscription import subscription_session


HARBOR = Path(__file__).resolve().parents[1]
FAKE = r'''
import os, sys
from pathlib import Path
argv = sys.argv[1:]
auth = Path(os.environ["CODEX_HOME"])
log = Path(__LOG__)
assert "CODEX_API_KEY" not in os.environ and "OPENAI_API_KEY" not in os.environ
assert "CODEX_ACCESS_TOKEN" not in os.environ
with log.open("a") as fp: fp.write(("sandbox" if "sandbox" in argv else "login" if "login" in argv else "logout") + "\n")
if "sandbox" in argv:
    assert "--" in argv and "--sandbox" not in argv and "linux" not in argv
    assert "HTTPS_PROXY" not in os.environ
    assert any(str(auth) in arg and '="deny"' in arg for arg in argv)
    if __MODE__ == "probe_fail": sys.exit(1)
    Path("write-probe").touch()
elif "login" in argv:
    assert argv[-2:] == ["login", "--device-auth"]
    assert 'forced_login_method="chatgpt"' in argv
    assert 'cli_auth_credentials_store="file"' in argv
    assert os.environ["HTTPS_PROXY"] == "http://127.0.0.1:47175"
    fake = auth/"auth.json"
    fake.write_text("{}")
    fake.chmod(0o600)
    if __MODE__ == "login_fail": sys.exit(1)
else:
    assert argv[-1] == "logout"
'''


class SubscriptionTests(unittest.TestCase):
    def setUp(self):
        self.scratch = tempfile.TemporaryDirectory(dir=HARBOR, prefix=".simbench-auth-test-")
        self.addCleanup(self.scratch.cleanup)
        self.root = Path(self.scratch.name)
        (self.root / "simbench").mkdir()
        self.log = self.root / "commands"
        self.proxy = "http://127.0.0.1:47175"

    def fake(self, mode="good"):
        binary = self.root / "codex"
        binary.write_text("#!" + sys.executable + "\n" + FAKE.replace("__MODE__", repr(mode))
                          .replace("__LOG__", repr(str(self.log))))
        binary.chmod(0o700)
        return binary

    def clean(self):
        self.assertEqual(list((self.root/"simbench"/".subscription").glob("session-*")), [])

    def test_success_scoped_login_logout_and_removal(self):
        with patch.dict(os.environ, {"CODEX_API_KEY": "synthetic", "OPENAI_API_KEY": "synthetic",
                                    "CODEX_ACCESS_TOKEN": "synthetic", "HTTPS_PROXY": "ambient"}):
            with subscription_session(self.root, self.fake(), self.proxy) as auth:
                self.assertTrue((auth/"auth.json").is_file())
                self.assertEqual(auth.stat().st_mode & 0o777, 0o700)
                self.assertNotEqual(auth, Path.home()/".codex")
        self.assertEqual(self.log.read_text().splitlines(), ["sandbox","login","logout"])
        self.clean()

    def test_sandbox_failure_never_logs_in(self):
        with self.assertRaisesRegex(ValueError, "Device login not started"):
            with subscription_session(self.root, self.fake("probe_fail"), self.proxy):
                self.fail("entered session")
        self.assertEqual(self.log.read_text().splitlines(), ["sandbox"])
        self.clean()

    def test_failed_login_still_cleans_up(self):
        with self.assertRaisesRegex(ValueError, "did not complete"):
            with subscription_session(self.root, self.fake("login_fail"), self.proxy):
                self.fail("entered session")
        self.assertEqual(self.log.read_text().splitlines(), ["sandbox","login","logout"])
        self.clean()


if __name__ == "__main__":
    unittest.main()
