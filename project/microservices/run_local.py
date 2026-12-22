"""Start the four services and the page without Docker, to develop and test.

Run from the "project" folder: python microservices/run_local.py     (Ctrl+C stops everything)
"""

import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PORTS = {"transcription": 8001, "nlp": 8002, "summarization": 8003, "export": 8004}
PAGE_PORT = 8502

environment = {**os.environ, "PYTHONPATH": str(HERE.parent / "src")}
commands = [
    [sys.executable, "-m", "uvicorn", "main:app", "--app-dir", str(HERE / name), "--port", str(port)]
    for name, port in PORTS.items()
]
commands.append([sys.executable, "-m", "streamlit", "run", str(HERE / "frontend" / "app.py"),
                 "--server.port", str(PAGE_PORT), "--server.headless", "true",
                 "--browser.gatherUsageStats", "false"])

processes = [subprocess.Popen(command, env=environment) for command in commands]
try:
    for process in processes:
        process.wait()
except KeyboardInterrupt:
    pass
finally:
    for process in processes:
        process.terminate()
