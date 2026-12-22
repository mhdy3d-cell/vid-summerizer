# The lecture summarizer as microservices

The same project, for the microservices course. The NLP code in `src/` is not changed: each
step of the pipeline becomes a small program of its own, and the programs talk over HTTP.

```
                      Page (Streamlit, port 8502)
        1 |              2 |              3 |              4 |
          v                v                v                v
   transcription          nlp         summarization        export
     port 8001         port 8002        port 8003         port 8004
      Whisper         spaCy, NLTK    TextRank, BART     Markdown, PDF
```

The page calls the services one after the other and passes the result of each one to the next.
The services do not know each other.

| Service | Request | Receives | Answers |
|---|---|---|---|
| `transcription` | `POST /transcribe` | a YouTube link | the text with its times |
| `nlp` | `POST /analyze` | the text with its times | sentences, lemmas, chapters |
| `summarization` | `POST /summarize` | sentences, lemmas, chapters | three summaries per chapter, overviews |
| `export` | `POST /pdf` or `/markdown` | the summarized lecture | the document |

Every service also answers `GET /health`, and shows its own documentation at `/docs`, for
example http://localhost:8002/docs.

## The words to know

- **Microservice:** a small program that does one job and answers requests over the network.
- **Image:** a frozen package with the program, Python and its libraries. The `Dockerfile`
  is the recipe to build it.
- **Container:** an image that is running. It is isolated from the other containers.
- **Docker Compose:** starts all the containers with one command. `docker-compose.yml` lists them.
- **Volume:** a folder that survives when a container is removed. We use it for the cache
  and for the Whisper and BART models.

## Run with Docker

Once only, on Windows:

1. Open PowerShell **as administrator**, run `wsl --install --no-distribution`, then restart.
2. Install [Docker Desktop](https://www.docker.com/products/docker-desktop/) and open it.

Then, from the `project` folder:

```powershell
docker compose -f microservices/docker-compose.yml up --build
```

Open http://localhost:8502. The first build is long, because it downloads Python and all the
libraries. The next ones reuse what is already built. Ctrl+C stops everything.

## Run without Docker

From the `project` folder, with its environment plus FastAPI:

```powershell
.venv\Scripts\python -m pip install fastapi==0.168.4
.venv\Scripts\python microservices\run_local.py
```

## What to show in the demo

1. **Each service works alone.** Open http://localhost:8002/docs, press "Try it out" and
   send a sentence. This page needs internet, the service does not.
2. **A failure stays in one place.** Summarize a lecture, then stop one service:

   ```powershell
   docker compose -f microservices/docker-compose.yml stop export
   ```

   Choose another method on the page: the download is missing, the summaries are still
   there. Bring it back with the same command and `start` instead of `stop`.

## Compared with the single program

`compare.py` runs both versions on the same lecture, with the transcript and the BART
summaries already in the cache. Measured without Docker, on this computer:

| Lecture | Single program | Services | Same result |
|---|---|---|---|
| Managing a Research Project | 0.57 s | 0.66 s | yes |
| The Internet | 0.62 s | 0.74 s | yes |

(Median of 5 runs, after a first run that is not counted.)

The result is exactly the same. The services add a small cost, because the data is turned
into JSON and sent at each step.

| | Single program (`app.py`) | Microservices |
|---|---|---|
| Simplicity | One program, easier to write and to debug | Five programs, plus Docker |
| A step crashes, for example without enough memory | The whole program stops | The other services keep running |
| Libraries | All of them together | Each service installs only its own |
| Scaling | Copy the whole program | Copy only the slow service, for example BART |
| Speed for one user | A little faster | A little slower |

For one user on one computer, the single program is the better choice. Microservices become
useful with many users, or with several teams working on different steps.

## Choices to explain

- **Why these four?** Each one has its own libraries and its own load. Transcription and
  summarization are heavy, the two others are light.
- **Why HTTP and not a message queue such as RabbitMQ?** It is simpler to follow. The price
  is that the page waits for the answer. With many users, a queue would let the slow
  requests wait their turn.
- **Why no Kubernetes?** It manages containers over many machines. We have one.
- **Who stores what?** Each service has its own volume and never reads the files of another.

## Limits

- The containers use the processor, not the graphics card, so a new lecture is much slower
  than with the original program. A lecture that is already in `cache/` stays fast.
- `src/transcribe.py` is copied into every image that needs `format_time` or `save_json`.
  With separate teams, this shared code would become a small library.
- There is no login. The ports are open to this computer only.
- The page accepts YouTube links only, not uploaded files.
