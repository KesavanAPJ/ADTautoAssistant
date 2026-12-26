"""Resilient Playwright driver: reliable actions first, healed selectors as fallback.

If a known selector stops matching, the driver snapshots the visible interactive
elements on the page, asks the locator (Gemini) to pick the best candidate by
index, retries with the candidate's real selector, and records the heal. When
no LLM is available, it fails with a clear error instead of guessing.
"""
from __future__ import annotations

import time
from typing import Any

from playwright.sync_api import Error as PlaywrightError
from playwright.sync_api import Locator, Page
from playwright.sync_api import TimeoutError as PlaywrightTimeoutError

from adt.automation.selectors import Target
from adt.llm.gemini import GeminiClient
from adt.llm.locator import heal_selector

_COLLECT_CANDIDATES_JS = """
(kind) => {
  const queries = {
    click: 'button, a, [role="button"], [role="link"], input[type="submit"], input[type="button"]',
    fill: 'input:not([type="hidden"]):not([type="submit"]):not([type="button"]):not([type="checkbox"]):not([type="radio"]), textarea',
    select: 'select',
    check: 'input[type="checkbox"], input[type="radio"]',
    any: 'button, a, input, select, textarea, [role="button"], [role="link"], [data-testid], [id]'
  };
  const query = queries[kind] || queries.any;

  function cssPath(el) {
    if (el.id) return '#' + CSS.escape(el.id);
    const tid = el.getAttribute('data-testid');
    if (tid) return '[data-testid="' + tid.replace(/\\\\/g, '\\\\\\\\').replace(/"/g, '\\\\"') + '"]';
    const parts = [];
    let node = el;
    while (node && node.nodeType === 1 && node.tagName.toLowerCase() !== 'body') {
      if (node.id) {
        parts.unshift('#' + CSS.escape(node.id));
        break;
      }
      const nodeTid = node.getAttribute('data-testid');
      if (nodeTid) {
        parts.unshift('[data-testid="' + nodeTid.replace(/\\\\/g, '\\\\\\\\').replace(/"/g, '\\\\"') + '"]');
        break;
      }
      let part = node.tagName.toLowerCase();
      const parent = node.parentElement;
      if (parent) {
        const sameTag = Array.from(parent.children).filter(c => c.tagName === node.tagName);
        if (sameTag.length > 1) part += ':nth-of-type(' + (sameTag.indexOf(node) + 1) + ')';
      }
      parts.unshift(part);
      node = parent;
    }
    return parts.join(' > ');
  }

  const seen = new Set();
  const out = [];
  for (const el of Array.from(document.querySelectorAll(query))) {
    if (seen.has(el)) continue;
    seen.add(el);
    const rect = el.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) continue;
    const style = window.getComputedStyle(el);
    if (style.display === 'none' || style.visibility === 'hidden') continue;
    const tag = el.tagName.toLowerCase();
    const type = (el.getAttribute('type') || '').toLowerCase();
    if (tag === 'input' && type === 'hidden') continue;
    const selector = cssPath(el);
    if (!selector) continue;
    let text = (el.innerText || el.value || '').trim();
    if (!text) text = el.getAttribute('aria-label') || el.getAttribute('placeholder') || el.getAttribute('title') || '';
    out.push({
      selector: selector,
      tag: tag,
      role: el.getAttribute('role') || '',
      type: type,
      testid: el.getAttribute('data-testid') || '',
      id: el.id || '',
      name: el.getAttribute('name') || '',
      text: text.slice(0, 120),
      aria_label: el.getAttribute('aria-label') || '',
      placeholder: el.getAttribute('placeholder') || '',
      href: el.getAttribute('href') || ''
    });
    if (out.length >= 80) break;
  }
  return out;
}
"""


class DriverError(RuntimeError):
    """Raised when a browser action cannot be completed."""


class ResilientDriver:
    """Small action layer over a Playwright page with selector healing."""

    def __init__(
        self,
        page: Page,
        llm: GeminiClient | None = None,
        *,
        timeout_ms: int = 8000,
        delay_ms: int = 0,
    ) -> None:
        self.page = page
        self.llm = llm
        self.timeout_ms = timeout_ms
        self.delay_ms = max(0, int(delay_ms))
        self.heals: list[dict[str, Any]] = []

    # ------------------------------------------------------------------ helpers
    def reset_heals(self) -> None:
        self.heals.clear()

    def _pause(self) -> None:
        """Optional pacing delay after an action (0 by default; used for headed demos)."""
        if self.delay_ms > 0:
            time.sleep(self.delay_ms / 1000.0)

    @staticmethod
    def _target_parts(target: Target | str, description: str | None = None) -> tuple[str, str]:
        if isinstance(target, Target):
            return target.selector, description or target.description or target.selector
        selector = str(target)
        return selector, description or selector

    def _wait_visible(self, selector: str) -> Locator | None:
        try:
            locator = self.page.locator(selector).first
            locator.wait_for(state="visible", timeout=self.timeout_ms)
            return locator
        except (PlaywrightError, PlaywrightTimeoutError):
            return None

    def _collect_candidates(self, kind: str) -> list[dict[str, Any]]:
        try:
            raw = self.page.evaluate(_COLLECT_CANDIDATES_JS, kind)
        except (PlaywrightError, PlaywrightTimeoutError):
            return []
        if not isinstance(raw, list):
            return []
        return [item for item in raw if isinstance(item, dict) and item.get("selector")]

    def _find(
        self,
        action: str,
        target: Target | str,
        description: str | None,
        kind: str,
    ) -> tuple[Locator, str]:
        selector, desc = self._target_parts(target, description)
        locator = self._wait_visible(selector)
        if locator is not None:
            return locator, selector

        # Selector failed -> try healing against the live page.
        candidates = self._collect_candidates(kind)
        if not candidates:
            raise DriverError(
                f"Could not {action} {desc!r}: selector {selector!r} did not match a visible "
                "element and no visible candidates were found on the page to heal from."
            )
        if self.llm is None or not getattr(self.llm, "available", False):
            raise DriverError(
                f"Could not {action} {desc!r}: selector {selector!r} did not match a visible "
                "element and selector healing is unavailable (offline / no Gemini key)."
            )
        healed = heal_selector(f"{selector} | {desc}", candidates, self.llm)
        if not healed:
            raise DriverError(
                f"Could not {action} {desc!r}: selector {selector!r} failed and selector healing "
                f"could not choose a replacement from {len(candidates)} live candidates."
            )
        healed_locator = self._wait_visible(healed)
        if healed_locator is None:
            raise DriverError(
                f"Could not {action} {desc!r}: original selector {selector!r} failed and the "
                f"healed selector {healed!r} did not match a visible element either."
            )
        self.heals.append(
            {
                "action": action,
                "description": desc,
                "original": selector,
                "healed": healed,
            }
        )
        return healed_locator, healed

    def _failure(self, action: str, desc: str, selector: str, exc: Exception) -> DriverError:
        first_line = str(exc).splitlines()[0] if str(exc) else type(exc).__name__
        return DriverError(f"Could not {action} {desc!r} with selector {selector!r}: {first_line}")

    # ------------------------------------------------------------------ actions
    def click(self, target: Target | str, description: str | None = None) -> str:
        """Click an element; returns the selector that was actually used."""
        locator, used = self._find("click", target, description, "click")
        _, desc = self._target_parts(target, description)
        try:
            locator.click(timeout=self.timeout_ms)
        except (PlaywrightError, PlaywrightTimeoutError) as exc:
            raise self._failure("click", desc, used, exc) from exc
        self._pause()
        return used

    def fill(self, target: Target | str, value: Any, description: str | None = None) -> str:
        """Fill an input or textarea; returns the selector that was actually used."""
        text = "" if value is None else str(value)
        locator, used = self._find("fill", target, description, "fill")
        _, desc = self._target_parts(target, description)
        try:
            locator.fill(text, timeout=self.timeout_ms)
        except (PlaywrightError, PlaywrightTimeoutError) as exc:
            raise self._failure("fill", desc, used, exc) from exc
        self._pause()
        return used

    def select(self, target: Target | str, value: Any, description: str | None = None) -> str:
        """Choose an <option> by its value; returns the selector that was actually used."""
        option = "" if value is None else str(value)
        locator, used = self._find("select", target, description, "select")
        _, desc = self._target_parts(target, description)
        try:
            locator.select_option(option, timeout=self.timeout_ms)
        except (PlaywrightError, PlaywrightTimeoutError) as exc:
            raise self._failure(f"select {option!r} in", desc, used, exc) from exc
        self._pause()
        return used

    def set_checked(self, target: Target | str, checked: bool, description: str | None = None) -> str:
        """Tick or untick a checkbox so its state matches ``checked``."""
        action = "check" if checked else "uncheck"
        locator, used = self._find(action, target, description, "check")
        _, desc = self._target_parts(target, description)
        try:
            if locator.is_checked() != bool(checked):
                if checked:
                    locator.check(timeout=self.timeout_ms)
                else:
                    locator.uncheck(timeout=self.timeout_ms)
        except (PlaywrightError, PlaywrightTimeoutError) as exc:
            raise self._failure(action, desc, used, exc) from exc
        self._pause()
        return used

    def text(self, target: Target | str, description: str | None = None) -> str:
        """Return the visible text of an element (healing allowed)."""
        locator, used = self._find("read text from", target, description, "any")
        _, desc = self._target_parts(target, description)
        try:
            return locator.inner_text(timeout=self.timeout_ms).strip()
        except (PlaywrightError, PlaywrightTimeoutError) as exc:
            raise self._failure("read text from", desc, used, exc) from exc

    # ------------------------------------------------------- non-healing helpers
    def exists(self, target: Target | str) -> bool:
        selector, _ = self._target_parts(target)
        try:
            return self.page.locator(selector).count() > 0
        except (PlaywrightError, PlaywrightTimeoutError):
            return False

    def text_if_visible(self, target: Target | str) -> str:
        """Return an element's text if present and visible, else '' (no waiting, no healing)."""
        selector, _ = self._target_parts(target)
        try:
            matches = self.page.locator(selector)
            if matches.count() == 0:
                return ""
            first = matches.first
            if not first.is_visible():
                return ""
            return first.inner_text(timeout=1000).strip()
        except (PlaywrightError, PlaywrightTimeoutError):
            return ""

    def current_url(self) -> str:
        return self.page.url

    def screenshot(self, path: str, full_page: bool = True) -> None:
        self.page.screenshot(path=path, full_page=full_page)
