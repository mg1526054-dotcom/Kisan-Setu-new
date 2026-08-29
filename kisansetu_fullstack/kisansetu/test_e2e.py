"""
End-to-End Automated Test Suite for KisanSetu API and Frontend.
"""
import urllib.request
import json
import sys

BASE = "http://127.0.0.1:8000"


def test_endpoint(url, method="GET", data=None):
    req = urllib.request.Request(url, method=method)
    if data:
        req.add_header("Content-Type", "application/json")
        body = json.dumps(data).encode("utf-8")
    else:
        body = None
    with urllib.request.urlopen(req, data=body) as res:
        assert res.status == 200, f"Status {res.status} for {url}"
        return json.loads(res.read().decode("utf-8"))


def run_all_tests():
    print("1. Testing /api/health...")
    h = test_endpoint(f"{BASE}/api/health")
    assert h["status"] == "ok"
    print("   -> OK (/api/health is healthy)")

    print("2. Testing /api/crops...")
    crops = test_endpoint(f"{BASE}/api/crops")
    assert len(crops) == 5
    crop_names = [c["name"] for c in crops]
    print(f"   -> OK (Found {len(crops)} crops: {', '.join(crop_names)})")

    print("3. Testing /api/markets?crop=Potato...")
    markets = test_endpoint(f"{BASE}/api/markets?crop=Potato")
    assert len(markets) == 5
    print(f"   -> OK (Found {len(markets)} markets for Potato)")

    print("4. Testing /api/history?crop_id=1&market_id=1...")
    hist = test_endpoint(f"{BASE}/api/history?crop_id=1&market_id=1")
    assert len(hist) > 50
    first_pt = hist[0]
    assert "modal_price" in first_pt and "arrivals_qty" in first_pt
    print(f"   -> OK (Retrieved {len(hist)} weekly price/arrival data points)")

    print("5. Testing POST /api/forecast...")
    fc = test_endpoint(
        f"{BASE}/api/forecast",
        method="POST",
        data={"crop_id": 1, "market_id": 1, "target_date": "2026-09-01"},
    )
    assert "predicted_min" in fc and "predicted_max" in fc
    assert "predicted_median" in fc and "confidence" in fc
    assert "risk_level" in fc and len(fc["drivers"]) >= 3
    assert "advisory" in fc and "model_metrics" in fc
    print(f"   -> OK (Forecast: Rs.{fc['predicted_min']} - Rs.{fc['predicted_max']}/q, Median: Rs.{fc['predicted_median']}, Risk: {fc['risk_level']})")

    print("6. Testing /api/recent_forecasts...")
    recent = test_endpoint(f"{BASE}/api/recent_forecasts?limit=5")
    assert len(recent) > 0
    print(f"   -> OK (Found {len(recent)} recent forecast logs from DB)")

    print("7. Testing static frontend & assets...")
    with urllib.request.urlopen(f"{BASE}/") as res:
        assert res.status == 200
        html = res.read().decode("utf-8")
        assert "KisanSetu" in html
        assert "price-chart" in html
    with urllib.request.urlopen(f"{BASE}/static/style.css") as res:
        assert res.status == 200
    with urllib.request.urlopen(f"{BASE}/static/script.js") as res:
        assert res.status == 200
    with urllib.request.urlopen(f"{BASE}/static/vendor/chart.umd.js") as res:
        assert res.status == 200
    print("   -> OK (All HTML, CSS, JS, and vendor Chart.js assets loaded successfully)")

    print("\n=======================================================")
    print(">>> ALL END-TO-END VERIFICATION CHECKS PASSED PERFECTLY!")
    print("=======================================================")


if __name__ == "__main__":
    run_all_tests()
