import requests

payload = {
    "features": {
        "ProductKey": 8108,
        "HierarchyLevel1": 80445,
        "HierarchyLevel2": 28611,
        "Supplier": 13194,
        "DIorDOM": "DOM",
        "Status": "RI",
        "SpringSummer": False,
        "Seasonal": False,
        "aw_mean": 40,
        "aw_std": 5,
        "fw_mean": 50,
        "fe_mean": -0.1,
        "fe_abs": 0.2,
        "aw_last4": 38,
        "aw_last8": 39,
        "aw_slope": -1.2,
        "SalePriceIncVAT": 29.99
    }
}

r = requests.post("http://127.0.0.1:8000/predict", json=payload, timeout=10)
print(r.status_code, r.json())
