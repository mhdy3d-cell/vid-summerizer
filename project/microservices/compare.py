"""Compare the services with the original program: same result? how much slower?

The services must be running (run_local.py or Docker Compose).
Run from the "project" folder: python microservices/compare.py [YouTube link]
"""

import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path += [str(HERE.parent / "src"), str(HERE / "frontend")]

import client
from preprocess import load_spacy
from summarize import summarize_lecture

link = sys.argv[1] if len(sys.argv) > 1 else "https://www.youtube.com/watch?v=AuPkYT8wv9w"
load_spacy()  # already loaded in the NLP service: the comparison must be fair

start = time.perf_counter()
original = summarize_lecture(link)
original_seconds = time.perf_counter() - start

start = time.perf_counter()
services, seconds = client.summarize_lecture(link)
services_seconds = time.perf_counter() - start

print(f"Same result: {'yes' if services == original else 'NO'}")
print(f"One program: {original_seconds:.2f} s")
print(f"Services:    {services_seconds:.2f} s")
for service, value in seconds.items():
    print(f"  {service}: {value:.2f} s")
sys.exit(services != original)
