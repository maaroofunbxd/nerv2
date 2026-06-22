#uv sync --group benchmark
#locust -f scripts/locust.py --host http://127.0.0.1:8080
import random
import urllib.parse
from locust import HttpUser, between, task

# Realistic dataset of Indian supermarket queries
INDIAN_SUPERMARKET_QUERIES = [
    "tata sampann toor dal",
    "fortune mustard oil",
    "aashirvaad atta 10kg",
    "amul butter 500g",
    "haldiram bhujia sev",
    "maggi 2 minute noodles",
    "surf excel easy wash",
    "britannia marie gold",
    "cadbury dairy milk family pack",
    "mdh garam masala",
    "catch coriander powder",
    "taj mahal tea bags",
    "nescafe classic coffee",
    "amul taaza milk",
    "basmati rice 5kg",
    "idli dosa batter",
    "dettol liquid handwash",
    "vim dishwash bar",
    "colgate maxfresh paste",
    "parachute coconut hair oil"
]

class GLiNERUser(HttpUser):
    # Simulates user think time between requests (0.1 to 0.5 seconds)
    wait_time = between(0.1, 0.5)

    @task
    def tag_query(self):
        # 1. Randomly pick an Indian grocery query
        query = random.choice(INDIAN_SUPERMARKET_QUERIES)

        # 2. Define your API parameters exactly as required by production
        params = {
            "adapter": "ss-unbxd-aapac-prod-live-dmart-multi-store56271744729216",
            "q": query,
            "threshold": "0.5"
        }
        
        # 3. Safely URL-encode all query parameters together
        # This handles spaces (e.g. "toor dal" -> "toor+dal") and special characters automatically
        query_string = urllib.parse.urlencode(params)
        target_url = f"/tag?{query_string}"

        # 4. Fire the GET request
        self.client.get(target_url)