/* Resizable splitters, drawer pinning, and card maximize/collapse (v3.1 §3, zero CDN). */
(function () {
  var LAYOUT_KEY = "qfep_panel_layout";
  var PIN_KEY = "qfep_drawer_pinned";
  var scheduledScan = false;

  function readLayout() {
    try {
      var raw = window.localStorage.getItem(LAYOUT_KEY);
      var obj = raw ? JSON.parse(raw) : {};
      return obj && typeof obj === "object" ? obj : {};
    } catch (_err) {
      return {};
    }
  }

  function writeLayout(data) {
    try {
      window.localStorage.setItem(LAYOUT_KEY, JSON.stringify(data || {}));
    } catch (_err) {
      /* ignore storage quota / private mode */
    }
  }

  function triggerResize() {
    window.dispatchEvent(new Event("resize"));
    window.setTimeout(function () {
      window.dispatchEvent(new Event("resize"));
    }, 60);
  }

  function clampVal(el, val) {
    var lo = parseFloat(el.dataset.min || "25");
    var hi = parseFloat(el.dataset.max || "75");
    if (el.dataset.cssVar === "--drawer-width") {
      hi = Math.min(hi || 960, Math.max(lo, Math.floor(window.innerWidth * 0.6)));
    }
    return Math.min(hi, Math.max(lo, val));
  }

  function resolveTarget(el) {
    var sel = el.dataset.targetSelector;
    if (sel) {
      var found = el.closest(sel) || document.querySelector(sel);
      if (found) return found;
    }
    return el.parentElement || document.documentElement;
  }

  function applyValue(el, val) {
    var v = Math.round(clampVal(el, val) * 10) / 10;
    var unit = el.dataset.unit || "%";
    var cssVar = el.dataset.cssVar || "--split-left";
    var target = resolveTarget(el);
    var formatted = (unit === "px" ? Math.round(v) : v) + unit;
    if (cssVar === "--drawer-width") {
      if (document.documentElement.style.getPropertyValue(cssVar) !== formatted) {
        document.documentElement.style.setProperty(cssVar, formatted);
      }
    } else if (target && target.style.getPropertyValue(cssVar) !== formatted) {
      target.style.setProperty(cssVar, formatted);
    }
    var nextStr = String(unit === "px" ? Math.round(v) : v);
    if (el.getAttribute("aria-valuenow") !== nextStr) {
      el.setAttribute("aria-valuenow", nextStr);
    }
    return unit === "px" ? Math.round(v) : v;
  }

  function currentVal(el) {
    var saved = readLayout();
    var sk = el.dataset.storageKey;
    if (sk && saved[sk] !== undefined && !isNaN(Number(saved[sk]))) {
      return Number(saved[sk]);
    }
    var def = parseFloat(el.dataset.default || "55");
    return isNaN(def) ? 55 : def;
  }

  function syncDockedClass() {
    var ws = document.getElementById("md3-tab-content");
    if (!ws) return;
    var hasOpenDrawer = Boolean(ws.querySelector(".md3-drawer.is-open"));
    var isPinned = ws.classList.contains("md3-results--docked");
    var want = Boolean(isPinned && hasOpenDrawer);
    if (ws.classList.contains("md3-results--docked-open") !== want) {
      ws.classList.toggle("md3-results--docked-open", want);
    }
    var pinBtn = ws.querySelector("[data-md3-pin-drawer]");
    if (pinBtn) {
      if (pinBtn.classList.contains("is-active") !== isPinned) {
        pinBtn.classList.toggle("is-active", isPinned);
      }
      var pressed = isPinned ? "true" : "false";
      if (pinBtn.getAttribute("aria-pressed") !== pressed) {
        pinBtn.setAttribute("aria-pressed", pressed);
      }
    }
  }

  function observeDrawers() {
    if (!window.MutationObserver) return;
    var drawers = document.querySelectorAll(".md3-detail-drawer, #md3-tab-content");
    for (var i = 0; i < drawers.length; i++) {
      var d = drawers[i];
      if (d.dataset.qfepClassObs) continue;
      d.dataset.qfepClassObs = "1";
      new MutationObserver(function () {
        syncDockedClass();
      }).observe(d, { attributes: true, attributeFilter: ["class"] });
    }
  }

  function attachSplitter(el) {
    applyValue(el, currentVal(el));
    if (el.dataset.qfepWired) return;
    el.dataset.qfepWired = "1";

    el.addEventListener("dblclick", function (ev) {
      ev.preventDefault();
      var def = parseFloat(el.dataset.default || "55");
      var saved = readLayout();
      if (el.dataset.storageKey) {
        saved[el.dataset.storageKey] = def;
        writeLayout(saved);
      }
      applyValue(el, def);
      triggerResize();
    });

    el.addEventListener("keydown", function (ev) {
      var orient = el.dataset.orientation || "vertical";
      var isDrawer = el.dataset.cssVar === "--drawer-width";
      var unit = el.dataset.unit || "%";
      var step = unit === "px" ? 16 : 2;
      var lo = parseFloat(el.dataset.min || "25");
      var hi = parseFloat(el.dataset.max || "75");
      var cur = currentVal(el);
      var next = null;
      if (ev.key === "Home") {
        next = lo;
      } else if (ev.key === "End") {
        next = hi;
      } else if (orient === "vertical" && ev.key === "ArrowLeft") {
        next = cur + (isDrawer ? step : -step);
      } else if (orient === "vertical" && ev.key === "ArrowRight") {
        next = cur + (isDrawer ? -step : step);
      } else if (orient === "horizontal" && ev.key === "ArrowUp") {
        next = cur - step;
      } else if (orient === "horizontal" && ev.key === "ArrowDown") {
        next = cur + step;
      }
      if (next === null) return;
      ev.preventDefault();
      var applied = applyValue(el, next);
      var saved = readLayout();
      if (el.dataset.storageKey) {
        saved[el.dataset.storageKey] = applied;
        writeLayout(saved);
      }
      triggerResize();
    });

    el.addEventListener("pointerdown", function (ev) {
      if (ev.button !== 0) return;
      ev.preventDefault();
      var startX = ev.clientX;
      var startY = ev.clientY;
      var orient = el.dataset.orientation || "vertical";
      var unit = el.dataset.unit || "%";
      var isDrawer = el.dataset.cssVar === "--drawer-width";
      var target = resolveTarget(el);
      var rect = target ? target.getBoundingClientRect() : { width: window.innerWidth, height: 480 };
      var startVal = currentVal(el);
      el.classList.add("is-dragging");
      document.body.classList.add("md3-resizing");

      function onMove(mv) {
        var next;
        if (isDrawer) {
          next = startVal - (mv.clientX - startX);
        } else if (orient === "horizontal") {
          next = startVal + (mv.clientY - startY);
        } else if (unit === "%") {
          var w = Math.max(300, rect.width || window.innerWidth);
          next = startVal + ((mv.clientX - startX) / w) * 100.0;
        } else {
          next = startVal + (mv.clientX - startX);
        }
        applyValue(el, next);
      }

      function onUp(mv) {
        window.removeEventListener("pointermove", onMove);
        window.removeEventListener("pointerup", onUp);
        window.removeEventListener("pointercancel", onUp);
        el.classList.remove("is-dragging");
        document.body.classList.remove("md3-resizing");
        onMove(mv);
        var finalVal = parseFloat(el.getAttribute("aria-valuenow") || String(startVal));
        var saved = readLayout();
        if (el.dataset.storageKey) {
          saved[el.dataset.storageKey] = finalVal;
          writeLayout(saved);
        }
        triggerResize();
      }

      window.addEventListener("pointermove", onMove);
      window.addEventListener("pointerup", onUp);
      window.addEventListener("pointercancel", onUp);
    });
  }

  function scanSplitters() {
    var nodes = document.querySelectorAll("[data-splitter]");
    for (var i = 0; i < nodes.length; i++) {
      attachSplitter(nodes[i]);
    }
    observeDrawers();
    syncDockedClass();
  }

  function scheduleScan() {
    if (scheduledScan) return;
    scheduledScan = true;
    window.requestAnimationFrame(function () {
      scheduledScan = false;
      scanSplitters();
    });
  }

  document.addEventListener("click", function (ev) {
    var maxBtn = ev.target && ev.target.closest ? ev.target.closest("[data-md3-maximize]") : null;
    if (maxBtn) {
      var cid = maxBtn.getAttribute("data-md3-maximize");
      var card = cid ? document.getElementById(cid) : maxBtn.closest(".md3-card");
      if (card) {
        card.classList.toggle("md3-card--maximized");
        maxBtn.setAttribute("aria-pressed", card.classList.contains("md3-card--maximized") ? "true" : "false");
        triggerResize();
      }
      return;
    }
    var colBtn = ev.target && ev.target.closest ? ev.target.closest("[data-md3-collapse]") : null;
    if (colBtn) {
      var ccid = colBtn.getAttribute("data-md3-collapse");
      var ccard = ccid ? document.getElementById(ccid) : colBtn.closest(".md3-card");
      if (ccard) {
        var collapsed = ccard.classList.toggle("is-collapsed");
        colBtn.setAttribute("aria-expanded", collapsed ? "false" : "true");
        if (!collapsed) triggerResize();
      }
    }
  });

  document.addEventListener("keydown", function (ev) {
    if (ev.key !== "Escape") return;
    var maxCard = document.querySelector(".md3-card--maximized");
    var fsCards = document.querySelectorAll("[id$='-primary-card'], .md3-card");
    var inlineFs = null;
    for (var i = 0; i < fsCards.length; i++) {
      if (fsCards[i].style && fsCards[i].style.position === "fixed") {
        inlineFs = fsCards[i];
        break;
      }
    }
    var targetCard = maxCard || inlineFs;
    if (targetCard) {
      if (maxCard) maxCard.classList.remove("md3-card--maximized");
      if (inlineFs) {
        var fsBtn = inlineFs.querySelector("[id$='-fullscreen-btn']");
        if (fsBtn) fsBtn.click();
      }
      triggerResize();
      return;
    }
    var ws = document.getElementById("md3-tab-content");
    var isPinned = ws && ws.classList.contains("md3-results--docked");
    if (!isPinned) {
      var closeBtn = document.querySelector(".md3-detail-drawer.is-open [id$='-drawer-close-btn']");
      if (closeBtn) closeBtn.click();
    }
  });

  window.qfepResetPanelLayout = function () {
    try {
      window.localStorage.removeItem(LAYOUT_KEY);
      window.localStorage.setItem(PIN_KEY, "false");
    } catch (_err) {
      /* ignore */
    }
    document.documentElement.style.removeProperty("--drawer-width");
    var nodes = document.querySelectorAll("[data-splitter]");
    for (var i = 0; i < nodes.length; i++) {
      var def = parseFloat(nodes[i].dataset.default || "55");
      applyValue(nodes[i], def);
    }
    var maxed = document.querySelectorAll(".md3-card--maximized");
    for (var j = 0; j < maxed.length; j++) {
      maxed[j].classList.remove("md3-card--maximized");
    }
    var collapsed = document.querySelectorAll(".is-collapsed");
    for (var k = 0; k < collapsed.length; k++) {
      collapsed[k].classList.remove("is-collapsed");
    }
    syncDockedClass();
    triggerResize();
    return Date.now();
  };

  function boot() {
    scanSplitters();
    if (window.MutationObserver) {
      new MutationObserver(function () {
        scheduleScan();
      }).observe(document.body, { childList: true, subtree: true });
    }
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", boot);
  } else {
    boot();
  }
})();
