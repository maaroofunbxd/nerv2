#uv sync --group benchmark
#locust -f scripts/locust.py --host http://127.0.0.1:8080
import random
import urllib.parse
from locust import HttpUser, between, task

# Updated query list to mirror the defaults in Script 2
DEFAULT_QUERIES = [
    "mango icecream",
    "red running shoes",
    "blue cotton shirt",
]


class GLiNERUser(HttpUser):
    # Simulates user think time between requests (0.1 to 0.5 seconds)
    wait_time = between(0.1, 0.5)

    @task
    def tag_query(self):
        # 1. Pick a random query from the list
        query = random.choice(DEFAULT_QUERIES)

        # 2. URL-encode the query string just like Script 2 does
        encoded_query = urllib.parse.quote_plus(query)

        # 3. Target the GET /tag endpoint with the query parameter
        target_url = f"/tag?q={encoded_query}"

        # 4. Execute the GET request
        self.client.get(target_url)