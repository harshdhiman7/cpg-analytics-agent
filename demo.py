import requests

API_URL = "http://127.0.0.1:8000/api/v1/analyze"

response = requests.post(
    API_URL,
    json={
        "query": "Forecast demand for BAG SNACKS for 10 weeks"
    },
    timeout=180
)

print(response.json())