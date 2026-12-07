(function () {
  "use strict";

  if (typeof window === "undefined") {
    return;
  }

  function _isAlive(cy) {
    if (!cy || typeof cy !== "object") {
      return false;
    }
    if (cy._qfepDestroyed) {
      return false;
    }
    if (typeof cy.destroyed === "function") {
      try {
        if (cy.destroyed()) {
          return false;
        }
      } catch (_err) {
        return false;
      }
    }
    var priv = cy._private;
    if (!priv || !priv.renderer) {
      return false;
    }
    var cont = typeof cy.container === "function" ? cy.container() : priv.container;
    if (cont && cont.isConnected === false) {
      return false;
    }
    return true;
  }

  function _cancelPending(cy) {
    if (!cy || typeof cy !== "object") {
      return;
    }
    cy._qfepDestroyed = true;

    if (Array.isArray(cy._qfepRafIds)) {
      for (var i = 0; i < cy._qfepRafIds.length; i += 1) {
        try {
          window.cancelAnimationFrame(cy._qfepRafIds[i]);
        } catch (_e) {}
      }
      cy._qfepRafIds.length = 0;
    }

    if (Array.isArray(cy._qfepTimerIds)) {
      for (var j = 0; j < cy._qfepTimerIds.length; j += 1) {
        try {
          window.clearTimeout(cy._qfepTimerIds[j]);
        } catch (_e) {}
      }
      cy._qfepTimerIds.length = 0;
    }

    if (Array.isArray(cy._qfepPendingLayouts)) {
      for (var k = 0; k < cy._qfepPendingLayouts.length; k += 1) {
        var lay = cy._qfepPendingLayouts[k];
        if (lay && typeof lay.stop === "function") {
          try {
            lay.stop();
          } catch (_e) {}
        }
      }
      cy._qfepPendingLayouts.length = 0;
    }

    if (Array.isArray(cy._qfepPendingAnims)) {
      for (var m = 0; m < cy._qfepPendingAnims.length; m += 1) {
        var anim = cy._qfepPendingAnims[m];
        if (anim && typeof anim.stop === "function") {
          try {
            anim.stop();
          } catch (_e) {}
        }
      }
      cy._qfepPendingAnims.length = 0;
    }

    try {
      if (typeof cy.stop === "function" && cy._private && cy._private.renderer) {
        cy.stop(true, false);
      }
    } catch (_e) {}
  }

  function _patchMethod(proto, name, wrapperFactory) {
    var orig = proto[name];
    if (typeof orig !== "function") {
      return;
    }
    proto[name] = wrapperFactory(orig);
  }

  function _patchCytoscapeLifecycle(cyInstance) {
    if (!cyInstance || typeof cyInstance !== "object") {
      return;
    }
    var proto = Object.getPrototypeOf(cyInstance);
    if (!proto || proto._qfepNotifyGuarded) {
      return;
    }
    proto._qfepNotifyGuarded = true;

    _patchMethod(proto, "headless", function (orig) {
      return function () {
        if (!this || !this._private || !this._private.renderer) {
          return true;
        }
        try {
          return orig.apply(this, arguments);
        } catch (_err) {
          return true;
        }
      };
    });

    _patchMethod(proto, "getFitViewport", function (orig) {
      return function () {
        if (!_isAlive(this)) {
          return { zoom: 1, pan: { x: 0, y: 0 } };
        }
        try {
          return orig.apply(this, arguments);
        } catch (_err) {
          return { zoom: 1, pan: { x: 0, y: 0 } };
        }
      };
    });

    var safeThisMethods = [
      "fit",
      "center",
      "viewport",
      "zoom",
      "pan",
      "notify",
      "endBatch",
      "resize",
      "forceRender",
      "trigger",
    ];
    for (var i = 0; i < safeThisMethods.length; i += 1) {
      (function (mName) {
        _patchMethod(proto, mName, function (orig) {
          return function () {
            if (!_isAlive(this)) {
              return this;
            }
            try {
              return orig.apply(this, arguments);
            } catch (_err) {
              return this;
            }
          };
        });
      })(safeThisMethods[i]);
    }

    _patchMethod(proto, "layout", function (orig) {
      return function (opts) {
        if (!_isAlive(this)) {
          return {
            run: function () { return this; },
            stop: function () { return this; },
            on: function () { return this; },
            one: function () { return this; },
            off: function () { return this; },
            promiseOn: function () { return Promise.resolve(); },
          };
        }
        var safeOpts = opts;
        if (opts && typeof opts === "object" && opts.animate) {
          safeOpts = Object.assign({}, opts, {
            stop: opts.stop,
          });
        }
        var lay = orig.call(this, safeOpts);
        if (lay && typeof lay === "object") {
          if (!Array.isArray(this._qfepPendingLayouts)) {
            this._qfepPendingLayouts = [];
          }
          this._qfepPendingLayouts.push(lay);
          if (typeof lay.run === "function") {
            var origRun = lay.run;
            var cyRef = this;
            lay.run = function () {
              if (!_isAlive(cyRef)) {
                return lay;
              }
              try {
                return origRun.apply(this, arguments);
              } catch (_err) {
                return lay;
              }
            };
          }
        }
        return lay;
      };
    });

    _patchMethod(proto, "animate", function (orig) {
      return function () {
        if (!_isAlive(this)) {
          return this;
        }
        try {
          var res = orig.apply(this, arguments);
          return res;
        } catch (_err) {
          return this;
        }
      };
    });

    _patchMethod(proto, "animation", function (orig) {
      return function () {
        if (!_isAlive(this)) {
          return {
            play: function () { return this; },
            pause: function () { return this; },
            stop: function () { return this; },
            reverse: function () { return this; },
            rewind: function () { return this; },
            promise: function () { return Promise.resolve(); },
          };
        }
        var anim = orig.apply(this, arguments);
        if (anim && typeof anim === "object") {
          if (!Array.isArray(this._qfepPendingAnims)) {
            this._qfepPendingAnims = [];
          }
          this._qfepPendingAnims.push(anim);
        }
        return anim;
      };
    });

    _patchMethod(proto, "destroy", function (orig) {
      return function () {
        _cancelPending(this);
        try {
          return orig.apply(this, arguments);
        } catch (_err) {
          return this;
        }
      };
    });
  }

  function _scanNode(node) {
    if (!node || node.nodeType !== 1) {
      return;
    }
    if (node._cyreg && node._cyreg.cy) {
      _patchCytoscapeLifecycle(node._cyreg.cy);
    }
    if (typeof node.querySelectorAll === "function") {
      var children = node.querySelectorAll("div");
      for (var i = 0; i < children.length; i += 1) {
        var child = children[i];
        if (child._cyreg && child._cyreg.cy) {
          _patchCytoscapeLifecycle(child._cyreg.cy);
        }
      }
    }
  }

  function _cleanupRemovedNode(node) {
    if (!node || node.nodeType !== 1) {
      return;
    }
    if (node._cyreg && node._cyreg.cy) {
      _cancelPending(node._cyreg.cy);
    }
    if (typeof node.querySelectorAll === "function") {
      var children = node.querySelectorAll("div");
      for (var i = 0; i < children.length; i += 1) {
        var child = children[i];
        if (child._cyreg && child._cyreg.cy) {
          _cancelPending(child._cyreg.cy);
        }
      }
    }
  }

  window._qfepPatchCytoscapeLifecycle = _patchCytoscapeLifecycle;
  window._qfepCancelCytoscapePending = _cancelPending;

  var _qfepCyRef = window.cy;
  if (_qfepCyRef) {
    _patchCytoscapeLifecycle(_qfepCyRef);
  }
  try {
    Object.defineProperty(window, "cy", {
      configurable: true,
      get: function () {
        return _qfepCyRef;
      },
      set: function (val) {
        _qfepCyRef = val;
        _patchCytoscapeLifecycle(val);
      },
    });
  } catch (_err) {}

  function _installObserver() {
    var root = document.body || document.documentElement;
    if (!root || root._qfepCyObserverInstalled) {
      return;
    }
    root._qfepCyObserverInstalled = true;
    _scanNode(root);

    if (typeof MutationObserver === "function") {
      var observer = new MutationObserver(function (mutations) {
        for (var i = 0; i < mutations.length; i += 1) {
          var m = mutations[i];
          if (m.removedNodes) {
            for (var r = 0; r < m.removedNodes.length; r += 1) {
              _cleanupRemovedNode(m.removedNodes[r]);
            }
          }
          if (m.addedNodes && m.addedNodes.length) {
            (function (nodes) {
              window.requestAnimationFrame(function () {
                for (var a = 0; a < nodes.length; a += 1) {
                  _scanNode(nodes[a]);
                }
              });
            })(m.addedNodes);
          }
        }
      });
      observer.observe(root, { childList: true, subtree: true });
    }
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", _installObserver);
  } else {
    _installObserver();
  }
})();
