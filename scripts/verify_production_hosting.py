"""Verification script for production React static hosting through FastAPI."""

import sys
import re
from pathlib import Path

# Ensure project root in path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from fastapi.testclient import TestClient
from src.edge.api import app

client = TestClient(app)

print("--- Testing React Production Hosting via FastAPI ---")

# 1. GET /ui
res_ui = client.get("/ui")
assert res_ui.status_code == 200, f"Expected 200, got {res_ui.status_code}"
assert "<!doctype html>" in res_ui.text.lower()
assert '<div id="root"></div>' in res_ui.text
print("1. Root GET /ui: OK (200, HTML returned)")

# 2. Extract JS and CSS asset URLs from HTML
js_matches = re.findall(r'src="(/assets/[^"]+)"', res_ui.text)
css_matches = re.findall(r'href="(/assets/[^"]+\.css)"', res_ui.text)
print(f"Found {len(js_matches)} JS assets and {len(css_matches)} CSS assets in HTML shell.")

for js_path in js_matches:
    res_js = client.get(js_path)
    assert res_js.status_code == 200, f"Failed to load {js_path}: {res_js.status_code}"
    content_type = res_js.headers.get("content-type", "")
    assert "javascript" in content_type or "text" in content_type, f"Bad content-type for JS: {content_type}"
    print(f"2. JS Asset {js_path}: OK (200, MIME: {content_type}, size: {len(res_js.content)} bytes)")

for css_path in css_matches:
    res_css = client.get(css_path)
    assert res_css.status_code == 200, f"Failed to load {css_path}: {res_css.status_code}"
    content_type = res_css.headers.get("content-type", "")
    assert "css" in content_type, f"Bad content-type for CSS: {content_type}"
    print(f"3. CSS Asset {css_path}: OK (200, MIME: {content_type}, size: {len(res_css.content)} bytes)")

# 3. Direct navigation & refresh on all 8 nested frontend routes
nested_routes = [
    "/ui",
    "/ui/",
    "/ui/dataset",
    "/ui/research-results",
    "/ui/model-comparison",
    "/ui/ablation-study",
    "/ui/attack-detection",
    "/ui/model-information",
    "/ui/experiment-reports",
]

for route in nested_routes:
    res_route = client.get(route)
    assert res_route.status_code == 200, f"Route {route} returned {res_route.status_code}"
    assert '<div id="root"></div>' in res_route.text, f"Route {route} did not return SPA root"
    print(f"4. Direct navigation / refresh {route}: OK (200 SPA shell)")

# 4. Root redirect GET /
res_root = client.get("/", follow_redirects=False)
assert res_root.status_code in (200, 307, 308, 302), f"Root status {res_root.status_code}"
print(f"5. Root / endpoint: OK (Status {res_root.status_code})")

# 5. API requests alongside UI
h = client.get("/health").json()
assert h["status"] == "healthy"
cps = client.get("/checkpoints").json()
assert cps["total"] == 12

print("\n✓ ALL PRODUCTION STATIC HOSTING CHECKS PASSED WITH 100% SUCCESS!")

