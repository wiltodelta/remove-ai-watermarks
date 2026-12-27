# Clean an image in n8n

Upload a PNG or JPEG you generated or edited. By default the form downloads a separate
copy in the same format. It uses the [Python library](../../docs/python-api.md#remove-visible-marks)
to remove supported visible AI labels and strip AI metadata on your CPU.
This default leaves invisible watermarks alone. It requires no account or API key.

## Run the local example

From the repository root with Docker Compose installed, run

```sh
docker compose -f examples/n8n/compose.yaml up --build
```

Wait for n8n to start, then open [the local form](http://127.0.0.1:5678/form/clean-image).
Choose [demo_banana_before.png](../../demo_banana_before.png) and click **Process image**.
Compare the bottom right corner of the downloaded PNG with the original.
If the browser asks to allow downloads, allow one for this form.

Press Ctrl+C to stop. Run `docker compose -f examples/n8n/compose.yaml down`
to remove the demo containers.

## Connect an existing n8n instance

Import [clean-image.json](clean-image.json). The owner selects a backend once in
**Processing settings**. People using the form cannot change it. Both paths
return a copy in the binary field `data`. Connect a storage node before the
last form node to keep the file.

| Where processing runs | backend | mode | What you need |
| --- | --- | --- | --- |
| Local CPU | local | visible | The included cleaner |
| Your CUDA server | local | all | A GPU worker with the optional dependencies below |
| RAIW API | api | visible, metadata or all | A prepaid account and an n8n Bearer Auth credential |

### Private CPU service

To run just the cleaner on the same host as n8n, use
`docker compose -f examples/n8n/compose.yaml run --rm -p 127.0.0.1:8000:8000 cleaner`.
Set **localUrl** to `http://127.0.0.1:8000/clean` for n8n running directly
on that host. For n8n in another container, attach it to the cleaner's
Docker network and use `http://cleaner:8000/clean`. A loopback address inside
a container points to that container. The cleaner has no authentication.
Keep it on a private network. Use the API for n8n Cloud.

### Private NVIDIA GPU service

On a Linux CUDA machine, open `examples/n8n` and install the
[GPU prerequisites](../../docs/installation.md) in a Python 3.13 environment.
The default CPU container does not include these models.

```sh
python -m pip install 'remove-ai-watermarks[visible,qwen-zimage]==0.94.6' flask==3.1.3 gunicorn==27.0.1
gunicorn --no-control-socket --bind 127.0.0.1:8000 --timeout 900 app:app
```

Use the same host URL as above. Select **all** only for images of known AI
origin. The library checks for an invisible signal before regeneration.
Regeneration can change details. The first run may download model weights.
Missing CUDA or unavailable processing raises an error. No cloud retry runs.

### RAIW API

1. Protect the form with authentication before enabling paid jobs. Tell users
   their images will go to raiw.cc. Each new submission can spend your balance.
2. Get a key and check [prices](https://raiw.cc/api). Save the key in an n8n
   **Bearer Auth** credential. Select it in **Submit once to RAIW**,
   **Check job status** and **Download API result**. Keep keys out of the JSON.
3. Set **backend** to `api`. Start with `visible` for visible labels and AI
   metadata. Use `metadata` for tags alone. Use `all` for GPU regeneration
   of your own known AI images. Your machine needs no GPU for the API.

The workflow submits once, checks pending jobs every five seconds up to
60 times and downloads the result. A timeout does not cancel the job.
Check its status before submitting again. The local service is never used
as an automatic fallback.

Use a single still image up to 12 megapixels and keep the request under 16 MiB.
A failed request shows an error page. A successful download may be identical
to the original when there is nothing to remove. Check the copy before sharing.
The service uses temporary files and the workflow disables execution history.
The default demo has no authentication. Keep it on your own computer.
