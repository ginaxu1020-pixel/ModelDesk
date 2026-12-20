"""Optional offline headless Chrome/Edge verification using the installed browser.

Creates a temporary copy of the already sanitized report and injects only a local
UI test script. Never navigates to the backend, never uses a real browser profile.
"""

import argparse
import html
import json
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

TEST_SCRIPT = """<script>
(async () => {
  const checks = {};
  const nav = [...document.querySelectorAll('.nav-turn')];
  checks.roundCount = nav.length;
  checks.firstSelected = !document.getElementById('detail-1').hidden;
  nav[nav.length-1].click();
  checks.switchRound = !document.getElementById('detail-' + nav[nav.length-1].dataset.round).hidden && document.getElementById('detail-1').hidden;
  document.querySelector('.select-detail[data-round="1"]').click();
  checks.selectFromMessage = !document.getElementById('detail-1').hidden;
  const section = document.querySelector('#detail-1 details');
  section.querySelector('summary').click();
  checks.expand = section.open;
  section.querySelector('summary').click();
  checks.collapse = !section.open;
  const jump = document.querySelector('#detail-1 [data-tool]');
  if (jump) { jump.click(); checks.toolJump = document.getElementById(jump.dataset.tool).open; }
  const code = document.querySelector('.conversation .code-block pre code');
  checks.code = !!code && code.textContent.length > 0 && getComputedStyle(code).fontFamily.toLowerCase().includes('consolas');
  checks.copyButton = !!document.querySelector('.copy-code');
  let copied;
  Object.defineProperty(navigator, 'clipboard', {configurable:true, value:{writeText:async text => {copied=text;}}});
  const codeButton = document.querySelector('.conversation .copy-code');
  codeButton.click();
  await Promise.resolve();
  checks.copyPayload = copied === code.textContent && codeButton.textContent === '已复制';
  const wide = document.getElementById('wide-toggle'); wide.click();
  checks.wide = document.querySelector('.workspace').classList.contains('wide'); wide.click();
  checks.noHorizontalOverflow = document.documentElement.scrollWidth <= window.innerWidth + 2;
  checks.noRemoteResources = [...document.querySelectorAll('script[src],link[rel=stylesheet],img,iframe')].length === 0;
  const out = document.createElement('output'); out.id='browser-test-result'; out.hidden=true; out.textContent=JSON.stringify(checks);document.body.append(out);
})();
</script>"""


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("report", type=Path)
    parser.add_argument("--browser", type=Path)
    args = parser.parse_args()
    candidates = [args.browser, shutil.which("chrome"), shutil.which("msedge"), shutil.which("chromium"), shutil.which("google-chrome")]
    browser = next((str(p) for p in candidates if p and Path(p).is_file()), None)
    if not browser:
        raise SystemExit("No existing Chromium browser found")
    with tempfile.TemporaryDirectory(prefix="agent-demo-browser-", ignore_cleanup_errors=True) as name:
        folder = Path(name)
        page = folder / "check.html"
        page.write_text(args.report.read_text(encoding="utf-8").replace("</body>", TEST_SCRIPT + "</body>", 1), encoding="utf-8")
        for width, height in ((1366, 768), (780, 900)):
            process = subprocess.run([browser, "--headless=new", "--disable-gpu", "--disable-background-networking", "--disable-component-update", "--disable-sync", "--no-first-run", "--no-default-browser-check", "--host-resolver-rules=MAP * ~NOTFOUND", f"--user-data-dir={folder / ('profile-' + str(width))}", f"--window-size={width},{height}", "--virtual-time-budget=2500", "--dump-dom", page.as_uri()], capture_output=True, timeout=45)
            if process.returncode != 0:
                raise RuntimeError(f"Headless browser failed (exit {process.returncode})")
            output = process.stdout.decode("utf-8", errors="replace")
            result = re.search(r'<output id="browser-test-result"[^>]*>(.*?)</output>', output, flags=re.S)
            if not result:
                raise RuntimeError("Browser did not produce the UI check result")
            checks = json.loads(html.unescape(result.group(1)))
            print(f"{width}x{height}: {json.dumps(checks)}")
            if checks.pop("roundCount") != 17 or not all(checks.values()):
                raise AssertionError(f"UI check failed: {checks}")


if __name__ == "__main__":
    main()
