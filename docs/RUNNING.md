# Run the other parts

Everything here runs on your computer, without an account, a key or a paid service.

## The server

You need Python 3.12 in an [environment of its own](USING_THE_CHECK.md#before-you-start). In the root folder:

```sh
python -m pip install -e . -r requirements-server.txt
python -m devresolve_server build
python -m uvicorn devresolve_server.main:app --host 127.0.0.1 --port 8000 --no-access-log --no-proxy-headers
```

`-e` is needed, because the server reads its data from this folder. The second line writes the search index and prints `Indexed 20 passages into ...`. The third one keeps running. Stop it with Ctrl+C.

`http://127.0.0.1:8000/readyz` says whether the index is ready. Ask the server in a second terminal, in PowerShell:

```powershell
$body = @{ report = 'mean_squared_error(squared=False) needs RMSE'; target = '1.8.0'; prior = '1.3.2' } | ConvertTo-Json -Compress
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/v1/investigations -ContentType 'application/json' -Body $body
```

or in a POSIX shell:

```sh
curl -H 'Content-Type: application/json' -d '{"report":"mean_squared_error(squared=False) needs RMSE","target":"1.8.0","prior":"1.3.2"}' http://127.0.0.1:8000/v1/investigations
```

The answer names `root_mean_squared_error`, the reason and the documentation behind it. The server knows three such problems and says so when a report is about something else.

With Docker instead of Python:

```sh
docker build -t devresolve .
docker run --rm -p 127.0.0.1:8000:8000 devresolve
```

## The website

You need Node.js 22.13 or newer. In a second terminal:

```sh
cd frontend
npm ci
npm run dev
```

Open `http://localhost:5173`. Every page but the **Debugger** shows saved files from `frontend/public/`. The debugger calls the server at `http://127.0.0.1:8000`. Another address goes into `VITE_API_BASE_URL`, see `frontend/.env.example`. When no server runs, the debugger says so and all other pages work.

`npm run build` and then `npm run preview` show the built website at the same address. Stop `npm run dev` first.

## The agent

Use a clone of this repository. In a downloaded archive `ask` stops, because it asks Git whether its saved state is ignored. The agent has an environment of its own, for example in `.local/envs/graph`, because LangGraph brings many packages. In the root folder:

```sh
python -m pip install -e . -r src/devresolve/requirements-graph.txt
python -m devresolve.agent ask --scripted
python -m unittest discover -s tests -t . -p "test_agent*.py"
```

`--scripted` uses prewritten replies, so no model is asked. The command prints an answer and the id of its thread, and waits for a person. [The page of the agent](../src/devresolve/agent/README.md) shows how to approve it and what a real model needs. The tests need no key and no network.

## Tests

In the root folder, in the environment of the server and not in that of the agent:

```sh
python -m pip install -e . -r requirements-server.txt -r requirements-test.txt -r requirements-ml.txt
python -m unittest discover -s tests -t .
python -m evals.http_smoke
```

The last command starts the server several times on free ports, sends it right and wrong requests and stops it.
In `frontend/`:

```sh
npm run typecheck
npm run lint
npm run test
npm run build
```
`npm run test:browser` opens every page in Google Chrome. It needs the server too, with its index and an environment in the folder `.venv`.

## What is not here

- The settings of the hosts where the public website runs.
- The raw answers of the model. The study keeps its counts and a few chosen examples.
- The rest of the earlier studies. `evals/hosted_study`, `evals/retrieval_study`, `evals/search_study` and `evals/extraction` hold only what the agent and its study import, so those studies cannot be repeated here.
- The command that writes `frontend/public/data/site.json`. It reads studies that are not in this copy.
- The GitHub issues and the trained model behind `issue_audit.py`, `ml_data.py`, `ml_experiment.py` and `module_routing.py`. The code is here with its tests, but the experiment cannot be repeated. The server does not use it.
- A model. The server has an adapter for one, which is off. Without a key it answers with its fixed rules.
