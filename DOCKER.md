# Running Scholar Agent in Docker

One image, two uses:

1. **Hosted demo:** the app runs on your machine, and a Cloudflare tunnel gives
   it a public link. Your OpenAI key stays on your machine.
2. **Shareable demo:** others download the image as a password-protected file and
   run it with their own OpenAI key, for a limited time.

The OpenAI key is never inside the image. The build refuses to include `.env`.

## Before you build

- Docker: Docker Desktop with WSL 2 integration, or Docker Engine inside WSL.
- The weights and corpus on this machine: `python -m scripts.setup` must end with "Ready".
- `requirements.txt` must list every library the app uses; the build checks this.

Build the image you need from the repo root:

```bash
docker build -t scholar-agent:cpu --build-arg TORCH_VARIANT=cpu .   # runs anywhere, smaller
docker build -t scholar-agent:cuda --build-arg TORCH_VARIANT=cuda .   # NVIDIA GPU, much larger
```

To check that a GPU image sees your GPU:

```bash
docker run --rm --gpus all --entrypoint python scholar-agent:cuda -c "import torch; print(torch.cuda.is_available())"
```

## 1. Hosted demo with a public link

Set a password in `.env` (visitors must enter it), plus your key:

```
OPENAI_API_KEY=sk-...
APP_PASSWORD=choose-a-strong-password
QUESTIONS_PER_SESSION=10
QUESTIONS_TOTAL=200
```

Start the app and a tunnel. **ngrok** gives a fixed address: create a free account
at ngrok.com, then put your auth token and your free domain in `.env`:

```
NGROK_AUTHTOKEN=your-token
NGROK_DOMAIN=your-name.ngrok-free.app
```

```bash
docker compose --profile ngrok up -d                                                       # CPU
TORCH_VARIANT=cuda docker compose -f docker-compose.yml -f docker-compose.gpu.yml --profile ngrok up -d --build   # GPU
```

The app is then public at `https://<NGROK_DOMAIN>`, and also at http://localhost:8501.
Share the address and the password. On ngrok's free plan, visitors may first see
an ngrok notice page with a button to continue to the app.

A Cloudflare quick tunnel needs no account, but its address changes at every start,
and its free service comes without guarantees:

```bash
docker compose --profile cloudflare up -d
docker compose logs cloudflare | grep -o 'https://[a-z0-9-]*\.trycloudflare\.com' | tail -1
```

- Keep the machine awake and running; the containers restart by themselves after a reboot.
- `docker compose logs -f app` shows the app's log; `docker compose --profile ngrok down` stops everything.

## 2. Shareable demo file

Package the CPU image into one encrypted file (you choose a passphrase):

```bash
scripts/package_image.sh scholar-agent:cpu
```

Share `scholar-agent-cpu.tar.gz.gpg`, and send the passphrase separately.

**For the person receiving it:**

```bash
gpg --decrypt scholar-agent-cpu.tar.gz.gpg | gunzip | docker load
docker run --rm -p 8501:8501 -e OPENAI_API_KEY=sk-your-key -e DEMO_MINUTES=10 scholar-agent:cpu
```

Then open http://localhost:8501. The app shows the minutes left, stops after 10
minutes, and `--rm` removes the container. The loaded image stays on their machine
until they remove it with `docker rmi scholar-agent:cpu`.

Every question uses the OpenAI key of whoever runs the container.
