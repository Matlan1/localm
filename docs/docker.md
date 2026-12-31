# Docker

The LocaLM image runs the API server. It can also serve the [web page](#the-web-page). It needs an API key, and it answers over
HTTPS with LocaLM's own certificate.

- [First run](#first-run)
- [Choose an image](#choose-an-image)
- [Compose](#compose)
- [The web page](#the-web-page)
- [GPU](#gpu)
- [Data](#data)
- [Options](#options)
- [Updating](#updating)
- [Certificate](#certificate)
- [Host names](#host-names)
- [Problems](#problems)
- [Verify an image](#verify-an-image)
- [Build it yourself](#build-it-yourself)

## First run

Create an API key in a volume. It is printed once, so copy it:

```bash
docker run --rm -v localm-data:/data ghcr.io/matlan1/localm key generate
```

Download a model into the same volume:

```bash
docker run --rm -v localm-data:/data ghcr.io/matlan1/localm pull llama3.2-3b
```

Start the server:

```bash
docker run -d --name localm -v localm-data:/data -p 8642:8642 ghcr.io/matlan1/localm
```

Check that it answers, with your key in place of `KEY`:

```bash
curl -k https://localhost:8642/v1/models -H "Authorization: Bearer KEY"
```

Other programs can now use the server, if they accept its [certificate](#certificate). See
[connect other programs](connect-apps.md).

The commands below use the same port. Before you start another container with one of them, remove the running one. Your data stays
in the volume:

```bash
docker rm -f localm
```

## Choose an image

Images are at `ghcr.io/matlan1/localm`, for `linux/amd64`.

| Tag | For |
|---|---|
| `<version>`, `<version>-cpu`, `latest`, `cpu` | The processor |
| `<version>-vulkan`, `vulkan` | AMD and Intel cards |
| `<version>-cuda`, `cuda` | NVIDIA cards from the GTX 16 and RTX 20 series to the RTX 40 series |
| `<version>-cuda13`, `cuda13` | NVIDIA Blackwell cards (RTX 50 series and newer) |

`latest`, `cpu`, `vulkan`, `cuda` and `cuda13` move only with a stable release.

The images run GGUF models. PyTorch, for other Hugging Face models, is not included. The packages for the microphone and
the browser for the coding agent are not included either.

## Compose

This file uses the volume from [first run](#first-run), with the key and the models in it:

```yaml
services:
  localm:
    image: ghcr.io/matlan1/localm:latest
    ports:
      - "8642:8642"
    volumes:
      - localm-data:/data
    environment:
      LOCALM_ALLOWED_HOSTS: localm,nas,nas.local
    restart: unless-stopped
volumes:
  localm-data:
    external: true
```

Start it with `docker compose up -d`. `LOCALM_ALLOWED_HOSTS` lists the names you use to reach the server, see
[host names](#host-names).

Keep a restart policy such as `restart: unless-stopped`: when a restart of LocaLM fails while the server is
starting, the container ends, and the policy is what starts it again.

## The web page

Start the image with `gui`. This container takes the place of the one from [first run](#first-run):

```bash
docker run -d --name localm-gui -v localm-data:/data -p 8642:8642 \
  ghcr.io/matlan1/localm gui -H 0.0.0.0 -p 8642 --no-browser
```

Open `https://localhost:8642` and enter your key. The browser warns about the certificate until you
[trust it](#certificate). The API works at the same address.

Only chat is active at first. Turn on more on the **Plugins** page, or before you start the container:

```bash
docker run --rm -v localm-data:/data ghcr.io/matlan1/localm plugin install rag
```

The packages for the microphone (`voice`) are stored in the container and not in the volume. Install them on the **Plugins** page, signed
in with the owner key, or in the running container, and again after each update:

```bash
docker exec localm-gui localm plugin install voice
docker restart localm-gui
```

## GPU

### AMD and Intel

Use the `vulkan` image and pass the graphics device through:

```bash
docker run -d --name localm --device /dev/dri -v localm-data:/data -p 8642:8642 ghcr.io/matlan1/localm:vulkan
```

If the device on your host belongs to a group, add that group with `--group-add`.

### NVIDIA

The host needs the NVIDIA driver and the
[NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html). The CUDA
Toolkit is not needed.

```bash
docker run -d --name localm --gpus all -v localm-data:/data -p 8642:8642 ghcr.io/matlan1/localm:cuda
```

The driver must support CUDA 12.0 or newer for `cuda`, and CUDA 13.0 or newer for `cuda13`. `nvidia-smi` shows what yours supports.
Neither image supports the GTX 10 series or older cards.

The server checks the card when it starts. If it cannot use the card, the container prints the reason and exits. With `gui` this
check does not run, so look yourself:

```bash
docker exec localm-gui localm doctor
```

## Data

Everything is in the `/data` volume: models, settings, keys, certificates and logs. [Your data](data.md) describes the files.

The server runs as user id 10001. A named volume needs no preparation. If you mount a folder of the host, make it writable for that
user:

```bash
sudo chown 10001 PATH_ON_HOST
```

Chats are not saved unless you change the [privacy mode](privacy.md). The coding agent does save its sessions.

## Options

What you write after the image name goes to `localm serve`:

```bash
docker run -d --name localm -v localm-data:/data -p 8642:8642 ghcr.io/matlan1/localm serve llama3.2-3b -c 8192
```

Any other first word runs as a `localm` command, for example `key`, `pull`, `list` or `doctor`. `sh` and `bash` open a shell; add
`-it`.

Without a model name, the server loads the **Model at start** from the settings. If none is set there, or the one that is set
cannot be loaded, it starts without a model. A program that names a model gets it loaded with its first request.

To have a model loaded at every start, set it once, or give `:last` for the one that was loaded last:

```bash
docker run --rm -v localm-data:/data ghcr.io/matlan1/localm config start_model MODEL
```

| Option | Effect |
|---|---|
| `-e LOCALM_API_KEY=KEY` | Uses your own key, at least 8 characters, in place of the one in the volume |
| `-e LOCALM_ALLOWED_HOSTS=NAME,NAME` | Names the server answers to. See [host names](#host-names). |
| `-e LOCALM_CONTAINER_PORT=9000` | Another port inside the container. Publish that port with `-p`. |
| `-e LOCALM_ALLOW_NO_GPU=1` | Lets a `cuda` or `cuda13` image start without a graphics card |
| `serve --no-tls` | Plain HTTP. See [certificate](#certificate). |
| `serve --insecure` | Starts without a key. Everyone who can reach the port can use the server. |

To give a program its own key with fewer rights:

```bash
docker run --rm -v localm-data:/data ghcr.io/matlan1/localm key create dashboard --scope chat --scope models:read
```

## Updating

Pull the new image and create the container again, with the same tag and options as before. Your data stays in the volume. For the
processor image:

```bash
docker pull ghcr.io/matlan1/localm
docker rm -f localm
docker run -d --name localm -v localm-data:/data -p 8642:8642 ghcr.io/matlan1/localm
```

With Compose:

```bash
docker compose pull && docker compose up -d
```

`localm update` and **Update now** on the page do not work in a container.

## Certificate

LocaLM creates its own certificate authority in `/data/tls/` at the first start. Download it from
`https://HOST:8642/localm-ca.crt` and trust it on each device, or skip the check, as `curl -k` does. [TLS](tls.md) shows how to
trust it.

The certificate covers `localhost` and the names and addresses LocaLM finds inside the container. If you use the host's name or IP
address, the warning stays even after you trust the authority. To avoid that, use a reverse proxy, or mount your own certificate
and pass `serve --tls-cert FILE --tls-key FILE`.

Behind a reverse proxy that handles HTTPS, turn it off:

```bash
docker run -d --name localm -v localm-data:/data -p 8642:8642 ghcr.io/matlan1/localm serve --no-tls
```

Warning: the key is then sent unencrypted between the proxy and the container. Keep that connection on a private network.

## Host names

The server answers to `localhost`, to IP addresses and to the container id. Any other name gets `400 Host not allowed`, for example
the name of your server (`nas.local`) or the service name in Compose (`localm`). List such names in `LOCALM_ALLOWED_HOSTS`,
separated by commas.

### A client in a container: `host.docker.internal`

If LocaLM runs directly on your computer and only the client runs in a container, the client reaches LocaLM as
`host.docker.internal`. [From a program in Docker](connect-apps.md#from-a-program-in-docker) shows how to allow that name, and what to
do if the client still cannot connect.

## Problems

`docker logs localm` shows why a container stopped.

| Message | What to do |
|---|---|
| `refusing to start. This container listens on every interface` | Create a key ([first run](#first-run)) or pass `LOCALM_API_KEY`. |
| `no NVIDIA GPU is visible` | Start with `--gpus all`, and install the NVIDIA Container Toolkit. |
| `Use the cuda13 image tag instead` | Your card needs the image named in the message. |
| `the host driver ... supports CUDA ...` | Update the NVIDIA driver of the host. |
| 401 `Invalid or missing API key` | Send the key as `Authorization: Bearer KEY`. |

See also [troubleshooting](troubleshooting.md).

## Verify an image

This checks that the image was built by the project's release workflow. It needs the GitHub command line tool:

```bash
gh attestation verify oci://ghcr.io/matlan1/localm:<version> --repo Matlan1/localm
```

## Build it yourself

Run this in a clone of the repository. `BACKEND` is `cpu`, `vulkan`, `cuda` or `cuda13`:

```bash
docker build --platform linux/amd64 -f docker/Dockerfile --build-arg BACKEND=vulkan -t localm:vulkan .
```

The CUDA images download about 1 GB. The computer that builds them needs no graphics card.
