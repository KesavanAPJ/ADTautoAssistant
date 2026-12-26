"""Browser fixtures for end-to-end Playwright tests."""
from __future__ import annotations

from typing import Iterator

import pytest


@pytest.fixture(scope="session")
def browser() -> Iterator[object]:
    from playwright.sync_api import sync_playwright

    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(headless=True)
        try:
            yield browser
        finally:
            browser.close()


@pytest.fixture
def page(browser) -> Iterator[object]:
    context = browser.new_context(viewport={"width": 1366, "height": 950})
    page = context.new_page()
    page.set_default_timeout(5000)
    try:
        yield page
    finally:
        try:
            page.close()
        finally:
            context.close()
