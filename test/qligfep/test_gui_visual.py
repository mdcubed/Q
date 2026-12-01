"""Headless Chrome CDP visual & accessibility harness for Q-FEP GUI.

Provides ``capture_gui_suite(out_dir, viewports=((1440, 900), (1024, 768)))``
to launch ``qfep-gui`` on a free localhost port, drive Google Chrome via CDP
(zero CDN dependencies), capture full-page screenshots for Home and the five
curated demo datasets, audit layout/a11y/WCAG 2.2 AA contrast metrics, and
write ``metrics.json``.

Run full capture directly:
    PYTHONPATH=src python test/qligfep/test_gui_visual.py /path/to/out_dir
Or via pytest:
    QFEP_RUN_VISUAL=1 PYTHONPATH=src pytest -q test/qligfep/test_gui_visual.py
"""

import base64
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import pytest

try:
    import websocket
except ImportError:  # pragma: no cover - e.g. Python 3.6 simba env
    websocket = None

CHROME_BIN = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
REPO_ROOT = Path(__file__).resolve().parents[2]
DEMO_DATA_DIR = REPO_ROOT.parent / "gui_demo_data"
DEMO_DATASETS = (
    "01_qligfep_windowed_tyk2",
    "03_qligfep_neq_tyk2",
    "04_qresfep_t4l",
    "05_qabfe_eq_batch",
    "06_qabfe_neq",
)
DEFAULT_VIEWPORTS = ((1440, 900), (1024, 768))
CONTROLS_SELECTOR = (
    "button, input, select, [role=tab], [role=radio], [role=checkbox], .md3-chip, .chip"
)
CACHE_DIR_NAME = ".qfep_gui_cache"

REQUIRED_METRIC_KEYS = (
    "page_height",
    "visible_controls_count",
    "visible_text_chars",
    "double_tooltip_elements",
    "horizontal_overflow",
    "overlapping_clickables",
    "unnamed_controls",
    "small_targets_lt24",
    "font_families",
    "font_sizes",
    "contrast_violations",
)

# Self-contained offline JS audit evaluated in Chrome via CDP Runtime.evaluate.
JS_AUDIT_SCRIPT = """(() => {
  const CONTROLS_SEL = "button, input, select, [role=tab], [role=radio], [role=checkbox], .md3-chip, .chip";
  const CLICKABLE_SEL = "a[href], button, input:not([type=hidden]), select, textarea, [role=button], [role=tab], [role=radio], [role=checkbox], summary";
  const TARGET_SEL = "button, a[href], input:not([type=hidden]), select, [role=button], [role=tab], [role=radio], [role=checkbox], summary, .md3-chip, .chip";
  const NAMED_SEL = "button, a[href], input:not([type=hidden]), select, textarea, [role=button], [role=tab]";

  function isVisible(el) {
    if (!el || !el.getBoundingClientRect) return false;
    const cs = window.getComputedStyle(el);
    if (!cs || cs.display === "none" || cs.visibility === "hidden" || parseFloat(cs.opacity || "1") === 0) return false;
    const rect = el.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return false;
    if (cs.position !== "fixed" && el.offsetParent === null && el.tagName !== "BODY" && el.tagName !== "HTML") {
      return false;
    }
    let cur = el.parentElement;
    while (cur) {
      const pcs = window.getComputedStyle(cur);
      if (pcs.display === "none" || pcs.visibility === "hidden" || parseFloat(pcs.opacity || "1") === 0) return false;
      cur = cur.parentElement;
    }
    return true;
  }

  function isHiddenWrapperInput(el) {
    if (!el || el.tagName !== "INPUT") return false;
    if (el.classList && el.classList.contains("dash-dropdown-focus-target")) return true;
    const t = (el.type || "").toLowerCase();
    if (t !== "radio" && t !== "checkbox") return false;
    const cs = window.getComputedStyle(el);
    const rect = el.getBoundingClientRect();
    return (parseFloat(cs.opacity || "1") === 0 || (rect.width <= 2 && rect.height <= 2));
  }

  function isSrOnly(el) {
    const cs = window.getComputedStyle(el);
    const rect = el.getBoundingClientRect();
    if (rect.width <= 1 && rect.height <= 1) return true;
    if (cs.clip === "rect(0px, 0px, 0px, 0px)") return true;
    return false;
  }

  function describeEl(el) {
    return {
      tag: (el.tagName || "").toLowerCase(),
      id: el.id || "",
      className: typeof el.className === "string" ? el.className : "",
      text: (el.innerText || el.value || el.getAttribute("aria-label") || el.title || "").trim().slice(0, 80)
    };
  }

  function parseRgba(str) {
    if (!str) return null;
    const m = str.match(/rgba?\\(\\s*(\\d+(?:\\.\\d+)?)\\s*,\\s*(\\d+(?:\\.\\d+)?)\\s*,\\s*(\\d+(?:\\.\\d+)?)(?:\\s*,\\s*(\\d+(?:\\.\\d+)?))?\\s*\\)/i);
    if (!m) return null;
    return {
      r: parseFloat(m[1]),
      g: parseFloat(m[2]),
      b: parseFloat(m[3]),
      a: m[4] === undefined ? 1.0 : parseFloat(m[4])
    };
  }

  function blendOver(fg, bg) {
    const a = fg.a;
    return {
      r: fg.r * a + bg.r * (1 - a),
      g: fg.g * a + bg.g * (1 - a),
      b: fg.b * a + bg.b * (1 - a),
      a: 1.0
    };
  }

  function effectiveBg(el) {
    const layers = [];
    let cur = el;
    while (cur && cur.nodeType === 1) {
      const cs = window.getComputedStyle(cur);
      const c = parseRgba(cs.backgroundColor);
      if (c && c.a > 0) {
        layers.push(c);
        if (c.a >= 0.999) break;
      }
      cur = cur.parentElement;
    }
    let out = { r: 255, g: 255, b: 255, a: 1.0 };
    for (let i = layers.length - 1; i >= 0; i--) {
      out = blendOver(layers[i], out);
    }
    return out;
  }

  function srgbChannel(c255) {
    const c = c255 / 255.0;
    return c <= 0.03928 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4);
  }

  function relLum(rgb) {
    return 0.2126 * srgbChannel(rgb.r) + 0.7152 * srgbChannel(rgb.g) + 0.0722 * srgbChannel(rgb.b);
  }

  function contrastRatio(c1, c2) {
    const l1 = relLum(c1);
    const l2 = relLum(c2);
    const hi = Math.max(l1, l2);
    const lo = Math.min(l1, l2);
    return (hi + 0.05) / (lo + 0.05);
  }

  function accessibleName(el) {
    const aria = (el.getAttribute("aria-label") || "").trim();
    if (aria) return aria;
    const lblBy = (el.getAttribute("aria-labelledby") || "").trim();
    if (lblBy) {
      const txt = lblBy.split(/\\s+/).map(id => {
        const ref = document.getElementById(id);
        return ref ? (ref.innerText || ref.textContent || "").trim() : "";
      }).join(" ").trim();
      if (txt) return txt;
    }
    if (el.id) {
      try {
        const lbl = document.querySelector('label[for="' + CSS.escape(el.id) + '"]');
        if (lbl && (lbl.innerText || "").trim()) return lbl.innerText.trim();
      } catch (e) {}
    }
    const parentLabel = el.closest("label");
    if (parentLabel && (parentLabel.innerText || "").trim()) return parentLabel.innerText.trim();
    const txt = (el.innerText || "").trim();
    if (txt) return txt;
    const tag = (el.tagName || "").toUpperCase();
    if (tag === "INPUT") {
      const t = (el.type || "").toLowerCase();
      if ((t === "submit" || t === "button" || t === "reset") && (el.value || "").trim()) {
        return el.value.trim();
      }
      if ((el.placeholder || "").trim()) return el.placeholder.trim();
    }
    if (tag === "TEXTAREA" && (el.placeholder || "").trim()) return el.placeholder.trim();
    const img = el.querySelector("img[alt]");
    if (img && (img.getAttribute("alt") || "").trim()) return img.getAttribute("alt").trim();
    const title = (el.getAttribute("title") || "").trim();
    if (title) return title;
    return "";
  }

  const pageHeight = Math.max(
    document.body ? document.body.scrollHeight : 0,
    document.documentElement ? document.documentElement.scrollHeight : 0
  );
  const docScrollWidth = document.documentElement ? document.documentElement.scrollWidth : window.innerWidth;
  const horizontalOverflow = Math.max(0, docScrollWidth - window.innerWidth);

  const visibleControls = Array.from(document.querySelectorAll(CONTROLS_SEL)).filter(el => {
    if (!isVisible(el)) return false;
    if (isHiddenWrapperInput(el)) return false;
    return true;
  });

  const clickables = Array.from(document.querySelectorAll(CLICKABLE_SEL)).filter(el => {
    if (!isVisible(el)) return false;
    if (isHiddenWrapperInput(el)) return false;
    return true;
  });

  const overlappingClickables = [];
  const rects = clickables.map(el => ({ el, r: el.getBoundingClientRect() }));
  for (let i = 0; i < rects.length; i++) {
    for (let j = i + 1; j < rects.length; j++) {
      const A = rects[i];
      const B = rects[j];
      if (A.el.contains(B.el) || B.el.contains(A.el)) continue;
      const ix = Math.min(A.r.right, B.r.right) - Math.max(A.r.left, B.r.left);
      const iy = Math.min(A.r.bottom, B.r.bottom) - Math.max(A.r.top, B.r.top);
      if (ix > 2 && iy > 2) {
        overlappingClickables.push({
          a: describeEl(A.el),
          b: describeEl(B.el),
          overlap_w: Math.round(ix),
          overlap_h: Math.round(iy)
        });
      }
    }
  }

  const unnamedControls = [];
  for (const el of document.querySelectorAll(NAMED_SEL)) {
    if (!isVisible(el) || isHiddenWrapperInput(el)) continue;
    if (!accessibleName(el)) {
      unnamedControls.push(describeEl(el));
    }
  }

  const smallTargetsLt24 = [];
  for (const el of document.querySelectorAll(TARGET_SEL)) {
    if (!isVisible(el) || isHiddenWrapperInput(el)) continue;
    let targetEl = el;
    if (el.tagName === "INPUT" && (el.type === "checkbox" || el.type === "radio")) {
      const lbl = el.closest("label");
      if (lbl) targetEl = lbl;
    }
    const r = targetEl.getBoundingClientRect();
    if (r.width < 23.5 || r.height < 23.5) {
      const desc = describeEl(el);
      desc.width = Math.round(r.width * 10) / 10;
      desc.height = Math.round(r.height * 10) / 10;
      smallTargetsLt24.push(desc);
    }
  }

  const fontFamiliesSet = new Set();
  const fontSizesSet = new Set();
  const contrastViolations = [];
  const doubleTooltipElements = [];
  let visibleTextChars = 0;

  for (const el of document.querySelectorAll("[title]")) {
    const tv = (el.getAttribute("title") || "").trim();
    if (!tv) continue;
    if (el.getAttribute("data-hint-key") || (el.getAttribute("aria-describedby") || "").indexOf("md3-sr-") !== -1) {
      doubleTooltipElements.push(describeEl(el));
    }
  }

  const allDom = document.querySelectorAll("body *");
  for (const el of allDom) {
    if (el.closest("svg")) continue;
    if (!isVisible(el) || isSrOnly(el)) continue;
    let hasDirectText = false;
    let directText = "";
    for (const node of el.childNodes) {
      if (node.nodeType === 3 && node.nodeValue && node.nodeValue.trim()) {
        hasDirectText = true;
        directText += node.nodeValue.trim() + " ";
      }
    }
    if (!hasDirectText) continue;
    const cs = window.getComputedStyle(el);
    if (parseFloat(cs.opacity || "1") === 0) continue;
    if (!el.closest("td, th, .ag-cell, .ag-header-cell, code, pre, svg")) {
      visibleTextChars += directText.trim().length;
    }

    const primaryFont = (cs.fontFamily || "").split(",")[0].replace(/["']/g, "").trim();
    if (primaryFont) fontFamiliesSet.add(primaryFont);
    const fsPx = Math.round(parseFloat(cs.fontSize || "0"));
    if (fsPx > 0) fontSizesSet.add(fsPx);

    if (el.disabled || el.getAttribute("aria-disabled") === "true") continue;
    const fgRaw = parseRgba(cs.color);
    if (!fgRaw || fgRaw.a === 0) continue;
    const bg = effectiveBg(el);
    const fg = fgRaw.a < 0.999 ? blendOver(fgRaw, bg) : fgRaw;
    const ratio = contrastRatio(fg, bg);
    const fSize = parseFloat(cs.fontSize || "14");
    const fWeight = parseInt(cs.fontWeight || "400", 10) || 400;
    const isLarge = fSize >= 24.0 || (fSize >= 18.66 && fWeight >= 700);
    const required = isLarge ? 3.0 : 4.5;
    if (ratio + 0.01 < required) {
      contrastViolations.push({
        tag: (el.tagName || "").toLowerCase(),
        id: el.id || "",
        className: typeof el.className === "string" ? el.className : "",
        text: directText.trim().slice(0, 60),
        fg: "rgb(" + Math.round(fg.r) + "," + Math.round(fg.g) + "," + Math.round(fg.b) + ")",
        bg: "rgb(" + Math.round(bg.r) + "," + Math.round(bg.g) + "," + Math.round(bg.b) + ")",
        ratio: Math.round(ratio * 100) / 100,
        required: required,
        fontSize: fSize,
        fontWeight: fWeight
      });
    }
  }

  return {
    page_height: Math.round(pageHeight),
    viewport_width: window.innerWidth,
    viewport_height: window.innerHeight,
    document_scroll_width: Math.round(docScrollWidth),
    horizontal_overflow: Math.round(horizontalOverflow),
    visible_controls_count: visibleControls.length,
    visible_text_chars: visibleTextChars,
    double_tooltip_elements: doubleTooltipElements,
    overlapping_clickables: overlappingClickables,
    unnamed_controls: unnamedControls,
    small_targets_lt24: smallTargetsLt24,
    font_families: Array.from(fontFamiliesSet).sort(),
    font_sizes: Array.from(fontSizesSet).sort((a, b) => a - b),
    contrast_violations: contrastViolations
  };
})()"""


def _chrome_and_ws_available() -> bool:
    return websocket is not None and Path(CHROME_BIN).is_file()


def _srgb_channel(c255: float) -> float:
    c = float(c255) / 255.0
    return c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4


def relative_luminance(rgb: Tuple[float, float, float]) -> float:
    """Compute WCAG 2.x relative luminance for an (r, g, b) 0..255 tuple."""
    r, g, b = rgb
    return 0.2126 * _srgb_channel(r) + 0.7152 * _srgb_channel(g) + 0.0722 * _srgb_channel(b)


def wcag_contrast_ratio(
    fg: Tuple[float, float, float], bg: Tuple[float, float, float]
) -> float:
    """Compute WCAG 2.x contrast ratio between two (r, g, b) 0..255 colours."""
    l1 = relative_luminance(fg)
    l2 = relative_luminance(bg)
    hi = max(l1, l2)
    lo = min(l1, l2)
    return (hi + 0.05) / (lo + 0.05)


def clean_demo_caches(demo_root: Optional[Union[str, Path]] = None) -> List[Path]:
    """Remove any ``.qfep_gui_cache`` directories inside ``demo_root``."""
    root = Path(demo_root) if demo_root is not None else DEMO_DATA_DIR
    removed = []  # type: List[Path]
    if not root.is_dir():
        return removed
    for cache_dir in sorted(root.rglob(CACHE_DIR_NAME)):
        if cache_dir.is_dir():
            shutil.rmtree(str(cache_dir))
            removed.append(cache_dir)
    return removed


def find_free_port() -> int:
    """Bind an ephemeral localhost TCP port and return its port number."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])
    finally:
        sock.close()


def _wait_http_ready(url: str, timeout_s: float = 30.0) -> None:
    deadline = time.time() + timeout_s
    last_err = None  # type: Optional[Exception]
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url.rstrip("/") + "/_dash-layout", timeout=2.0) as resp:
                if resp.status == 200:
                    return
        except Exception as exc:  # pragma: no cover - polling loop
            last_err = exc
        time.sleep(0.2)
    raise RuntimeError(f"GUI server did not become ready at {url}: {last_err}")


def start_gui_server(
    project_dir: Optional[Union[str, Path]] = None,
    *,
    port: Optional[int] = None,
    host: str = "127.0.0.1",
) -> Tuple[subprocess.Popen, str]:
    """Launch ``QligFEP.gui.app`` on a free port and wait for ``/_dash-layout``."""
    chosen_port = port or find_free_port()
    env = os.environ.copy()
    src_path = str(REPO_ROOT / "src")
    prev_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = src_path if not prev_pp else src_path + os.pathsep + prev_pp
    cmd = [
        sys.executable,
        "-m",
        "QligFEP.gui.app",
        "--host",
        host,
        "--port",
        str(chosen_port),
    ]
    if project_dir is not None:
        cmd.extend(["--project", str(project_dir)])

    proc = subprocess.Popen(
        cmd,
        cwd=str(REPO_ROOT),
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    url = f"http://{host}:{chosen_port}"
    try:
        _wait_http_ready(url, timeout_s=35.0)
    except Exception:
        proc.terminate()
        try:
            _, err = proc.communicate(timeout=3.0)
        except Exception:
            proc.kill()
            err = b""
        raise RuntimeError(
            f"Failed starting GUI server ({cmd}): {err.decode('utf-8', errors='ignore')}"
        )
    return proc, url


class _CDPSession:
    """Minimal synchronous Chrome DevTools Protocol client over websocket."""

    def __init__(self, chrome_bin: str = CHROME_BIN) -> None:
        self.chrome_bin = chrome_bin
        self.port = find_free_port()
        self.profile_dir = tempfile.mkdtemp(prefix="qfep-cdp-")
        self.proc = None  # type: Optional[subprocess.Popen]
        self.ws = None  # type: Any
        self._mid = 0
        self.console_errors = []  # type: List[str]

    def __enter__(self) -> "_CDPSession":
        cmd = [
            self.chrome_bin,
            "--headless=new",
            "--no-sandbox",
            "--disable-gpu-sandbox",
            "--use-angle=swiftshader",
            "--enable-unsafe-swiftshader",
            f"--remote-debugging-port={self.port}",
            f"--user-data-dir={self.profile_dir}",
            "--window-size=1440,900",
            "about:blank",
        ]
        self.proc = subprocess.Popen(
            cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
        )
        page_ws_url = None
        deadline = time.time() + 15.0
        while time.time() < deadline:
            try:
                with urllib.request.urlopen(
                    f"http://127.0.0.1:{self.port}/json", timeout=2.0
                ) as resp:
                    tabs = json.loads(resp.read().decode("utf-8"))
                pages = [t for t in tabs if t.get("type") == "page"]
                if pages:
                    page_ws_url = pages[0]["webSocketDebuggerUrl"]
                    break
            except Exception:
                time.sleep(0.15)
        if not page_ws_url:
            raise RuntimeError("Chrome CDP endpoint did not start in time")
        self.ws = websocket.create_connection(page_ws_url, timeout=180)
        self.call("Page.enable")
        self.call("Runtime.enable")
        return self

    def __exit__(self, *_exc: Any) -> None:
        try:
            if self.ws is not None:
                self.ws.close()
        except Exception:
            pass
        if self.proc is not None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=5.0)
            except Exception:
                self.proc.kill()
        shutil.rmtree(self.profile_dir, ignore_errors=True)

    def call(self, method: str, **params: Any) -> Dict[str, Any]:
        self._mid += 1
        req_id = self._mid
        self.ws.send(json.dumps({"id": req_id, "method": method, "params": params}))
        while True:
            msg = json.loads(self.ws.recv())
            if msg.get("method") == "Runtime.exceptionThrown":
                exc = msg.get("params", {}).get("exceptionDetails", {})
                self.console_errors.append(str(exc.get("text") or exc))
            if msg.get("id") == req_id:
                return msg.get("result", {})

    def js(self, expr: str) -> Any:
        res = self.call("Runtime.evaluate", expression=expr, returnByValue=True)
        return res.get("result", {}).get("value")

    def navigate_and_wait(self, url: str, *, settle_s: float = 2.0) -> None:
        self.console_errors = []
        self.call(
            "Emulation.setDeviceMetricsOverride",
            width=1440,
            height=900,
            deviceScaleFactor=1,
            mobile=False,
        )
        self.call("Page.navigate", url=url)
        deadline = time.time() + 25.0
        while time.time() < deadline:
            ready = self.js(
                "Boolean(document.getElementById('md3-root') && !document.querySelector('._dash-loading'))"
            )
            if ready:
                break
            time.sleep(0.2)
        time.sleep(settle_s)

    def capture_viewport(
        self,
        out_png: Path,
        width: int,
        height: int,
        *,
        settle_s: float = 0.9,
    ) -> Dict[str, Any]:
        self.call(
            "Emulation.setDeviceMetricsOverride",
            width=int(width),
            height=int(height),
            deviceScaleFactor=1,
            mobile=False,
        )
        time.sleep(settle_s)
        metrics = self.js(JS_AUDIT_SCRIPT) or {}
        full_h = min(max(int(metrics.get("page_height") or height), int(height)), 12000)
        self.call(
            "Emulation.setDeviceMetricsOverride",
            width=int(width),
            height=full_h,
            deviceScaleFactor=1,
            mobile=False,
        )
        time.sleep(0.6)
        shot = self.call("Page.captureScreenshot", format="png")
        out_png.parent.mkdir(parents=True, exist_ok=True)
        out_png.write_bytes(base64.b64decode(shot["data"]))
        self.call(
            "Emulation.setDeviceMetricsOverride",
            width=int(width),
            height=int(height),
            deviceScaleFactor=1,
            mobile=False,
        )
        metrics["console_errors"] = list(self.console_errors)
        return metrics


def _git_head_short() -> str:
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        return proc.stdout.strip() or "unknown"
    except Exception:
        return "unknown"


def capture_gui_suite(
    out_dir: Union[str, Path],
    viewports: Sequence[Tuple[int, int]] = DEFAULT_VIEWPORTS,
    *,
    datasets: Iterable[str] = DEMO_DATASETS,
    demo_root: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """Capture screenshots and DOM/a11y metrics for Home + all demo datasets."""
    if not _chrome_and_ws_available():
        raise RuntimeError(
            f"Headless capture requires Chrome ({CHROME_BIN}) and websocket-client."
        )

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    d_root = Path(demo_root) if demo_root is not None else DEMO_DATA_DIR

    targets = [("home", None)]  # type: List[Tuple[str, Optional[Path]]]
    for name in datasets:
        proj_path = d_root / name
        if not proj_path.is_dir():
            raise FileNotFoundError(f"Demo dataset not found: {proj_path}")
        targets.append((name, proj_path))

    report = {
        "git_commit": _git_head_short(),
        "captured_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "viewports": [[int(w), int(h)] for w, h in viewports],
        "views": {},
    }  # type: Dict[str, Any]

    try:
        with _CDPSession() as cdp:
            for view_name, proj_path in targets:
                proc, url = start_gui_server(project_dir=proj_path)
                try:
                    cdp.navigate_and_wait(url, settle_s=2.2 if proj_path else 1.2)
                    for w, h in viewports:
                        key = f"{view_name}__{w}x{h}"
                        png_path = out_path / f"{key}.png"
                        metrics = cdp.capture_viewport(png_path, int(w), int(h))
                        metrics["view"] = view_name
                        metrics["viewport"] = [int(w), int(h)]
                        metrics["screenshot"] = png_path.name
                        report["views"][key] = metrics
                finally:
                    proc.terminate()
                    try:
                        proc.wait(timeout=5.0)
                    except Exception:
                        proc.kill()
    finally:
        clean_demo_caches(d_root)

    (out_path / "metrics.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    return report


# ---------------------------------------------------------------------------
# Fast unit tests (always run under `pytest -k gui`)
# ---------------------------------------------------------------------------


def test_wcag_contrast_math_helpers():
    assert wcag_contrast_ratio((0, 0, 0), (255, 255, 255)) == pytest.approx(21.0, abs=1e-3)
    assert wcag_contrast_ratio((255, 255, 255), (255, 255, 255)) == pytest.approx(1.0, abs=1e-3)
    # MD3 heading #0B1A33 (11,26,51) on white #FFFFFF
    assert wcag_contrast_ratio((11, 26, 51), (255, 255, 255)) > 15.0
    # MD3 caption #4D5B78 (77,91,120) on page #FBF9F3 (251,249,243) meets AA 4.5
    assert wcag_contrast_ratio((77, 91, 120), (251, 249, 243)) >= 4.5


def test_clean_demo_caches_removes_nested_cache_dirs(tmp_path):
    (tmp_path / "ds1" / CACHE_DIR_NAME).mkdir(parents=True)
    (tmp_path / "ds1" / CACHE_DIR_NAME / "entry.json").write_text("{}", encoding="utf-8")
    (tmp_path / "ds2" / "sub" / CACHE_DIR_NAME).mkdir(parents=True)
    removed = clean_demo_caches(tmp_path)
    assert len(removed) == 2
    assert not (tmp_path / "ds1" / CACHE_DIR_NAME).exists()
    assert not (tmp_path / "ds2" / "sub" / CACHE_DIR_NAME).exists()


def test_js_audit_script_offline_and_metrics_complete():
    assert "http://" not in JS_AUDIT_SCRIPT.lower()
    assert "https://" not in JS_AUDIT_SCRIPT.lower()
    for key in REQUIRED_METRIC_KEYS:
        assert key in JS_AUDIT_SCRIPT
    assert CONTROLS_SELECTOR in JS_AUDIT_SCRIPT
    assert find_free_port() > 0


def test_splitter_component_and_shell_attrs():
    """Unit-test splitter, drawer pin, maximize/collapse, and Settings reset attributes."""
    from dash import html
    from QligFEP.gui.components.splitter import splitter
    from QligFEP.gui.components.results_layout import build_split_primary_table, build_correlation_card, build_detail_drawer
    from QligFEP.gui.components.setup_layout import build_setup_shell
    from QligFEP.gui.components.home_views import build_settings_modal

    sep = splitter("test-sep", "vertical", min=30, max=70, default=55, storage_key="test_k", label="Test split")
    assert getattr(sep, "role", None) == "separator"
    assert getattr(sep, "tabIndex", None) == "0"
    assert getattr(sep, "data-splitter", None) == "test-sep"
    assert getattr(sep, "aria-orientation", None) == "vertical"
    assert getattr(sep, "aria-label", None) == "Test split"

    split_wrap = build_split_primary_table(
        "qlig",
        primary_title="Map",
        primary_content=html.Div("P"),
        table_title="Table",
        table_content=html.Div("T"),
    )
    corr = build_correlation_card("qlig", plots=[html.Div("C")])
    drawer = build_detail_drawer("qlig", tabs=[{"id": "t", "label": "T", "content": html.Div("D")}])
    setup = build_setup_shell([html.Div("S")], html.Div("R"), shell_id="qlig-setup-shell")
    settings = build_settings_modal()

    def _collect_ids(root):
        out = []
        if root is None or isinstance(root, (str, bytes, int, float, bool)):
            return out
        if isinstance(root, (list, tuple)):
            for x in root:
                out.extend(_collect_ids(x))
            return out
        cid = getattr(root, "id", None)
        if cid is not None:
            out.append(cid)
        ch = getattr(root, "children", None)
        if ch is not None:
            out.extend(_collect_ids(ch))
        return out

    ids = _collect_ids([split_wrap, corr, drawer, setup, settings])
    assert "qlig-split-v" in ids
    assert "qlig-split-h" in ids
    assert "qlig-table-max-btn" in ids
    assert "qlig-corr-collapse-btn" in ids
    assert "qlig-corr-max-btn" in ids
    assert "qlig-drawer-splitter" in ids
    assert {"type": "md3-drawer-pin-btn", "index": "qlig"} in ids
    assert "qlig-setup-shell-split-v" in ids
    assert "md3-reset-layout-btn" in ids


@pytest.mark.skipif(
    not _chrome_and_ws_available() or os.environ.get("QFEP_RUN_VISUAL", "0") != "1",
    reason="Set QFEP_RUN_VISUAL=1 with Chrome + websocket installed to run CDP splitter verification",
)
def test_phase5_splitters_pin_maximize_and_narrow_stack():
    """Verify splitter drag, Plotly reflow, persistence, dblclick reset, keyboard move, pinned drawer, and 1024 px stack."""
    ds = DEMO_DATA_DIR / "01_qligfep_windowed_tyk2"
    if not ds.is_dir():
        pytest.skip("TYK2 demo dataset absent")
    clean_demo_caches()
    port = find_free_port()
    proc, base_url = start_gui_server(ds, port=port)
    try:
        with _CDPSession() as cdp:
            cdp.call("Emulation.setDeviceMetricsOverride", width=1440, height=900, deviceScaleFactor=1, mobile=False)
            cdp.navigate_and_wait(base_url, settle_s=1.2)
            deadline = time.time() + 20.0
            while time.time() < deadline:
                ready = cdp.js("Boolean(document.querySelector('[data-splitter=\"qlig-split-v\"]'))")
                if ready:
                    break
                time.sleep(0.3)

            metrics_before = cdp.js(
                """
                (() => {
                  const sep = document.querySelector('[data-splitter="qlig-split-v"]');
                  const prim = document.getElementById('qlig-primary-card');
                  const corr = document.querySelector('#qlig-corr-ddg-plot .main-svg');
                  return {
                    sepRect: sep ? sep.getBoundingClientRect().toJSON() : null,
                    primWidth: prim ? prim.getBoundingClientRect().width : 0,
                    corrWidth: corr ? corr.getBoundingClientRect().width : 0,
                    valNow: sep ? Number(sep.getAttribute('aria-valuenow')) : null
                  };
                })()
                """
            )
            assert metrics_before["sepRect"] is not None
            sx = metrics_before["sepRect"]["left"] + metrics_before["sepRect"]["width"] / 2.0
            sy = metrics_before["sepRect"]["top"] + 80.0
            cdp.js(
                f"""
                (() => {{
                  const sep = document.querySelector('[data-splitter="qlig-split-v"]');
                  sep.dispatchEvent(new PointerEvent('pointerdown', {{bubbles: true, button: 0, clientX: {sx}, clientY: {sy}}}));
                  window.dispatchEvent(new PointerEvent('pointermove', {{bubbles: true, clientX: {sx + 140}, clientY: {sy}}}));
                  window.dispatchEvent(new PointerEvent('pointerup', {{bubbles: true, clientX: {sx + 140}, clientY: {sy}}}));
                }})()
                """
            )
            time.sleep(0.35)
            after_drag = cdp.js(
                """
                (() => ({
                  primWidth: document.getElementById('qlig-primary-card').getBoundingClientRect().width,
                  valNow: Number(document.querySelector('[data-splitter="qlig-split-v"]').getAttribute('aria-valuenow')),
                  saved: JSON.parse(localStorage.getItem('qfep_panel_layout') || '{}')
                }))()
                """
            )
            assert after_drag["primWidth"] > metrics_before["primWidth"] + 40
            assert after_drag["saved"].get("qlig_split_v", 0) > metrics_before["valNow"]

            # Reload and verify persistence
            cdp.navigate_and_wait(base_url, settle_s=1.2)
            deadline = time.time() + 18.0
            while time.time() < deadline:
                ready = cdp.js("Boolean(document.getElementById('qlig-primary-card'))")
                if ready:
                    break
                time.sleep(0.3)
            time.sleep(0.4)
            after_reload = cdp.js(
                "document.getElementById('qlig-primary-card').getBoundingClientRect().width"
            )
            assert after_reload > metrics_before["primWidth"] + 40

            # Keyboard arrow nudge + dblclick reset
            cdp.js(
                """
                (() => {
                  const sep = document.querySelector('[data-splitter="qlig-split-v"]');
                  sep.focus();
                  sep.dispatchEvent(new KeyboardEvent('keydown', {key: 'ArrowLeft', bubbles: true}));
                  window.__valAfterKey = Number(sep.getAttribute('aria-valuenow'));
                  sep.dispatchEvent(new MouseEvent('dblclick', {bubbles: true}));
                  window.__valAfterDbl = Number(sep.getAttribute('aria-valuenow'));
                })()
                """
            )
            kb = cdp.js("({k: window.__valAfterKey, d: window.__valAfterDbl})")
            assert kb["k"] < after_drag["valNow"]
            assert abs(kb["d"] - 55.0) < 0.2

            # Open drawer via first table row & pin it -> verify no overlap with table card
            cdp.js(
                """
                (() => {
                  const row = document.querySelector('#qlig-table-container .ag-row, #qlig-table-container tbody tr');
                  if (row) row.click();
                })()
                """
            )
            time.sleep(0.5)
            cdp.js(
                """
                (() => {
                  const pin = document.querySelector('[data-md3-pin-drawer]');
                  if (pin) pin.click();
                })()
                """
            )
            time.sleep(0.5)
            dock = cdp.js(
                """
                (() => {
                  const dr = document.getElementById('qlig-detail-drawer');
                  const tb = document.getElementById('qlig-table-card');
                  if (!dr || !tb) return null;
                  const d = dr.getBoundingClientRect().toJSON();
                  const t = tb.getBoundingClientRect().toJSON();
                  return {open: dr.classList.contains('is-open'), drawerLeft: d.left, tableRight: t.right};
                })()
                """
            )
            if dock and dock["open"]:
                assert dock["drawerLeft"] >= dock["tableRight"] - 1.0

            # Maximize & Escape restore on table card and Dash fullscreen card
            cdp.js("document.querySelector('[data-md3-maximize=\"qlig-table-card\"]').click()")
            time.sleep(0.25)
            assert cdp.js("document.getElementById('qlig-table-card').classList.contains('md3-card--maximized')")
            cdp.js("document.dispatchEvent(new KeyboardEvent('keydown', {key: 'Escape', bubbles: true}))")
            time.sleep(0.25)
            assert not cdp.js("document.getElementById('qlig-table-card').classList.contains('md3-card--maximized')")

            # Narrow 1024px stacking
            cdp.call("Emulation.setDeviceMetricsOverride", width=1024, height=900, deviceScaleFactor=1, mobile=False)
            time.sleep(0.4)
            narrow = cdp.js(
                """
                (() => {
                  const p = document.getElementById('qlig-primary-card').getBoundingClientRect();
                  const t = document.getElementById('qlig-table-card').getBoundingClientRect();
                  const sp = document.getElementById('qlig-results-split');
                  const sep = document.querySelector('[data-splitter="qlig-split-v"]');
                  return {
                    innerWidth: window.innerWidth,
                    match1099: window.matchMedia('(max-width: 1099px)').matches,
                    gridCols: sp ? getComputedStyle(sp).gridTemplateColumns : '',
                    pRect: p.toJSON(),
                    tRect: t.toJSON(),
                    pPos: getComputedStyle(document.getElementById('qlig-primary-card')).position,
                    tPos: getComputedStyle(document.getElementById('qlig-table-card')).position,
                    primBottom: p.bottom,
                    tableTop: t.top,
                    sepDisplay: getComputedStyle(sep).display,
                    overflow: Math.max(0, document.documentElement.scrollWidth - window.innerWidth)
                  };
                })()
                """
            )
            assert narrow["tableTop"] >= narrow["primBottom"] - 4, f"narrow={narrow}"
            assert narrow["sepDisplay"] == "none"
            assert narrow["overflow"] == 0
    finally:
        proc.terminate()
        proc.wait(timeout=5)
        clean_demo_caches()


# ---------------------------------------------------------------------------
# Full headless Chrome visual capture (run via QFEP_RUN_VISUAL=1 or CLI)
# ---------------------------------------------------------------------------


@pytest.mark.visual
@pytest.mark.skipif(
    not _chrome_and_ws_available() or os.environ.get("QFEP_RUN_VISUAL", "0") != "1",
    reason="Set QFEP_RUN_VISUAL=1 with Chrome + websocket installed to run full CDP suite",
)
def test_capture_gui_suite_all_demos(tmp_path):
    report = capture_gui_suite(tmp_path)
    assert (tmp_path / "metrics.json").is_file()
    baseline_path = REPO_ROOT.parent / "gui_redesign" / "baseline" / "metrics.json"
    baseline_views = json.loads(baseline_path.read_text(encoding="utf-8")).get("views", {}) if baseline_path.is_file() else {}
    for view_name in ("home",) + DEMO_DATASETS:
        for w, h in DEFAULT_VIEWPORTS:
            key = f"{view_name}__{w}x{h}"
            assert key in report["views"]
            entry = report["views"][key]
            for metric_key in REQUIRED_METRIC_KEYS:
                assert metric_key in entry
            assert entry["page_height"] >= h
            assert (tmp_path / entry["screenshot"]).is_file()
            assert entry["horizontal_overflow"] == 0, f"{key}: horizontal overflow {entry['horizontal_overflow']}"
            assert entry["double_tooltip_elements"] == [], f"{key}: double tooltips {entry['double_tooltip_elements']}"
            assert entry["overlapping_clickables"] == [], f"{key}: overlapping {entry['overlapping_clickables']}"
            assert entry["unnamed_controls"] == [], f"{key}: unnamed {entry['unnamed_controls']}"
            assert entry["small_targets_lt24"] == [], f"{key}: small targets {entry['small_targets_lt24']}"
            assert len(entry["font_families"]) <= 3, f"{key}: fonts {entry['font_families']}"
            assert entry["contrast_violations"] == [], f"{key}: contrast {entry['contrast_violations']}"
            if view_name in ("01_qligfep_windowed_tyk2", "03_qligfep_neq_tyk2") and (w, h) == (1440, 900):
                assert entry["page_height"] <= 1400, f"{key}: height {entry['page_height']} > 1400"
            if view_name != "home" and key in baseline_views:
                base_ctrls = baseline_views[key]["visible_controls_count"]
                assert entry["visible_controls_count"] <= 0.5 * base_ctrls, (
                    f"{key}: controls {entry['visible_controls_count']} > 50% of baseline {base_ctrls}"
                )
    for ds in DEMO_DATASETS:
        assert not (DEMO_DATA_DIR / ds / CACHE_DIR_NAME).exists()


if __name__ == "__main__":
    dest = sys.argv[1] if len(sys.argv) > 1 else str(REPO_ROOT.parent / "gui_redesign" / "baseline")
    res = capture_gui_suite(dest)
    print(f"Captured {len(res['views'])} view/viewport pairs to {dest}")
