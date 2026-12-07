(function () {
  var STORAGE_KEY = "qfep_hover_hints";
  var kbdBubble = null;
  var kbdTarget = null;

  function readHintsPref() {
    try {
      var raw = window.localStorage.getItem(STORAGE_KEY);
      if (raw === null) { return true; }
      return raw !== "false" && raw !== "0";
    } catch (e) {
      return true;
    }
  }

  function applyHintsPref(enabled) {
    if (!document.body) { return; }
    document.body.classList.toggle("md3-hints-off", !enabled);
    if (!enabled) {
      hideAllTooltips();
    }
  }

  function writeHintsPref(enabled) {
    try {
      window.localStorage.setItem(STORAGE_KEY, enabled ? "true" : "false");
    } catch (e) {}
    applyHintsPref(enabled);
  }

  function hideKbdBubble() {
    if (kbdBubble && kbdBubble.parentNode) {
      kbdBubble.parentNode.removeChild(kbdBubble);
    }
    kbdBubble = null;
    kbdTarget = null;
  }

  function hideAllTooltips() {
    hideKbdBubble();
    var openTips = document.querySelectorAll(".tooltip");
    for (var i = 0; i < openTips.length; i++) {
      openTips[i].classList.add("md3-tooltip-dismissed");
    }
  }

  function getHintText(el) {
    if (!el || !el.getAttribute) { return ""; }
    var ids = (el.getAttribute("aria-describedby") || "").trim().split(/\s+/);
    for (var i = 0; i < ids.length; i++) {
      if (!ids[i]) { continue; }
      var sr = document.getElementById(ids[i]);
      if (sr && sr.classList && sr.classList.contains("md3-hint-sr")) {
        var txt = (sr.textContent || "").trim();
        if (txt) { return txt; }
      }
    }
    return "";
  }

  function showKbdBubble(el, text) {
    hideKbdBubble();
    if (!readHintsPref() || !document.body) { return; }
    var bubble = document.createElement("div");
    bubble.className = "tooltip show md3-kbd-tooltip bs-tooltip-bottom";
    bubble.setAttribute("role", "tooltip");
    bubble.setAttribute("data-popper-placement", "bottom");
    var arrow = document.createElement("div");
    arrow.className = "tooltip-arrow";
    var inner = document.createElement("div");
    inner.className = "tooltip-inner";
    inner.textContent = text;
    bubble.appendChild(arrow);
    bubble.appendChild(inner);
    document.body.appendChild(bubble);

    var r = el.getBoundingClientRect();
    var br = bubble.getBoundingClientRect();
    var scrollY = window.scrollY || window.pageYOffset || 0;
    var scrollX = window.scrollX || window.pageXOffset || 0;
    var left = Math.max(8, Math.min(window.innerWidth - br.width - 8, r.left + r.width / 2 - br.width / 2));
    var top = r.bottom + 8;
    var place = "bottom";
    if (top + br.height > window.innerHeight - 8 && r.top - br.height - 8 >= 8) {
      top = r.top - br.height - 8;
      place = "top";
    }
    bubble.setAttribute("data-popper-placement", place);
    bubble.className = "tooltip show md3-kbd-tooltip bs-tooltip-" + place;
    bubble.style.position = "absolute";
    bubble.style.left = Math.round(left + scrollX) + "px";
    bubble.style.top = Math.round(top + scrollY) + "px";
    arrow.style.left = Math.round(Math.max(8, Math.min(br.width - 16, (r.left + r.width / 2) - left - 4))) + "px";
    kbdBubble = bubble;
    kbdTarget = el;
  }

  document.addEventListener("DOMContentLoaded", function () {
    applyHintsPref(readHintsPref());
  });
  if (document.body) {
    applyHintsPref(readHintsPref());
  }

  document.addEventListener("focusin", function (ev) {
    var t = ev.target;
    if (!t || !t.closest) { return; }
    if (!readHintsPref()) { return; }
    var isFocusVisible = true;
    try {
      isFocusVisible = t.matches(":focus-visible");
    } catch (e) {
      isFocusVisible = true;
    }
    if (!isFocusVisible) { return; }
    var txt = getHintText(t);
    if (txt) {
      showKbdBubble(t, txt);
    }
  }, true);

  document.addEventListener("focusout", function () {
    hideKbdBubble();
  }, true);

  document.addEventListener("mousedown", function () {
    hideKbdBubble();
  }, true);

  document.addEventListener("keydown", function (ev) {
    if (ev.key === "Escape") {
      hideAllTooltips();
    }
  }, true);

  function _syncAccessibleNames(root) {
    var scope = root && root.querySelectorAll ? root : document;
    var rows = scope.querySelectorAll(".md3-setting-row");
    for (var i = 0; i < rows.length; i += 1) {
      var row = rows[i];
      var lbl = row.getAttribute("data-a11y-label");
      if (!lbl) {
        var lblEl = row.querySelector(".md3-setting-label");
        lbl = lblEl ? (lblEl.textContent || "").trim() : "";
      }
      if (!lbl) { continue; }
      var inputs = row.querySelectorAll("input, textarea, select, [role='combobox']");
      for (var j = 0; j < inputs.length; j += 1) {
        var inp = inputs[j];
        if (!inp.getAttribute("aria-label") && !inp.getAttribute("aria-labelledby")) {
          inp.setAttribute("aria-label", lbl);
        }
      }
    }
    var toggles = scope.querySelectorAll(".md3-toggle-switch[data-a11y-label] input[type='checkbox']");
    for (var k = 0; k < toggles.length; k += 1) {
      var t = toggles[k];
      if (!t.getAttribute("aria-label")) {
        var wrap = t.closest(".md3-toggle-switch");
        if (wrap) {
          t.setAttribute("aria-label", wrap.getAttribute("data-a11y-label") || "");
        }
      }
    }
  }

  function _initA11yObserver() {
    if (!document.body) { return; }
    _syncAccessibleNames(document.body);
    if (typeof MutationObserver === "function" && !document.body._qfepA11yObserved) {
      document.body._qfepA11yObserved = true;
      var obs = new MutationObserver(function () {
        _syncAccessibleNames(document.body);
      });
      obs.observe(document.body, { childList: true, subtree: true });
    }
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", _initA11yObserver);
  } else {
    _initA11yObserver();
  }

  window.__qfepHints = {
    isEnabled: readHintsPref,
    setEnabled: writeHintsPref,
    hideAll: hideAllTooltips
  };
})();
