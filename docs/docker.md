# Running localm in Docker

By default the image runs `localm serve`: the OpenAI-compatible API server, without
the web GUI. It can also serve the web GUI (see [Web GUI](#web-gui)). It listens on
every interface inside the container, so it **refuses to start without an API key**,
and it serves **HTTPS** with localm's built-in certificate (see [tls.md](tls.md)).

Images are published to `ghcr.io/matlan1/localm` when a release is published; see
the package page for the tags that exist. You can always build the same image from
a checkout (see [Build it yourself](#build-it-yourself)).

| Tag | Contents |
|---|---|
| `<version>`, `<version>-cpu`, `latest`, `cpu` | llama.cpp CPU runtime |
| `<version>-vulkan`, `vulkan` | llama.cpp Vulkan runtime (Mesa drivers included) |
| `<version>-cuda`, `cuda` | llama.cpp CUDA runtime, CUDA 12 line: every NVIDIA architecture before Blackwell |
| `<version>-cuda13`, `cuda13` | llama.cpp CUDA runtime, CUDA 13 line: Blackwell (RTX 50-series and later) |

`latest`, `cpu`, `vulkan`, `cuda` and `cuda13` move only when the release is the
repository's latest release (never a pre-release). `latest` is the CPU image.
Images are `linux/amd64` only (on an arm64 host, build with `--platform linux/amd64`).

## First run

Create the API key in a volume. It is printed once:

```bash
docker run --rm -v localm-data:/data ghcr.io/matlan1/localm key generate
```

Download a model into the same volume (any `localm pull` spec works):

```bash
docker run --rm -v localm-data:/data ghcr.io/matlan1/localm pull owner/repo:model.gguf
```

Start the server:

```bash
docker run -d --name localm -v localm-data:/data -p 8642:8642 ghcr.io/matlan1/localm
```

The server loads the first registered chat model at startup. Call it with the key:

```bash
curl -k https://localhost:8642/v1/models -H "Authorization: Bearer <your key>"
```

Without a key, or with a wrong one, the API answers 401. With no key at all the
container exits with code 2 and prints how to create one.

To use a key you already have, pass it instead of creating one in the volume (8 or
more characters; prefer `localm key generate` for a hard-to-guess one):

```bash
docker run -d -v localm-data:/data -p 8642:8642 -e LOCALM_API_KEY=<key> ghcr.io/matlan1/localm
```

Scoped keys for individual clients are created the same way, for example
`docker run --rm -v localm-data:/data ghcr.io/matlan1/localm key create dashboard --scope models:read`.

## Web GUI

Start the image with `gui` as its first argument to serve the web GUI instead of the
API alone. The container binds every interface, so give it a key (8 or more
characters) and tell the GUI not to open a browser inside the container:

```bash
docker run -d --name localm-gui -e LOCALM_API_KEY=<key> -v localm-data:/data -p 8642:8642   ghcr.io/matlan1/localm gui -H 0.0.0.0 -p 8642 --no-browser
```

Open `https://localhost:8642` (the certificate is the local one described under
[Certificate](#certificate), so the browser warns until you trust the CA). The
container log prints an "Open the GUI" link. The API on the same port still needs the
key. This mode was checked with the published `0.3.1` CPU image under Podman on
Linux: the page loads with the title LocaLM and `/v1/models` answers 401 without the
key.

`gui` is a different command from the default `serve`, so the `serve` options below
(`serve <model-name>`, `serve --no-tls`) do not apply to it.

Docker Desktop (Windows and macOS) runs containers in a virtual machine. The project
has not run these images under Docker Desktop, so where its disk image lives and
whether a GPU can be passed through to it are not documented here; the
[GPU](#gpu) notes below describe Linux hosts.

## Verifying an image

Each published image carries a build provenance attestation that ties its digest to the workflow run and commit that built it:

```bash
gh attestation verify oci://ghcr.io/matlan1/localm:<version> --repo Matlan1/localm
```

## Compose

```yaml
services:
  localm:
    image: ghcr.io/matlan1/localm:latest
    ports:
      - "8642:8642"
    volumes:
      - localm-data:/data
    environment:
      LOCALM_API_KEY: ${LOCALM_API_KEY:?set LOCALM_API_KEY in .env}
      LOCALM_ALLOWED_HOSTS: localm,nas,nas.local
volumes:
  localm-data:
```

## Host names

The server answers only to names it knows as its own (see the Host check in
[security.md](security.md#host-header-check-dns-rebinding)).
Inside a container those are `localhost`, the container id and IP addresses, so
an IP address always works, but a name you reach it by gets `400 Host not
allowed`: the Docker host's name (`https://nas:8642`, `nas.local`) or the compose
service name a proxy container uses (`http://localm:8642`). List those names in
`LOCALM_ALLOWED_HOSTS`, comma-separated, as in the compose file above, or with
`docker run -e LOCALM_ALLOWED_HOSTS=nas,nas.local ...`. The `allowed_hosts`
setting in the data volume works too.

### A client in a container: `host.docker.internal`

A client running in a container (Open WebUI, for example) that reaches a localm
on the Docker host as `http://host.docker.internal:<port>` sends that name as
its `Host`, and localm refuses it with `400 Host not allowed` until the name is
listed. List it on the machine that runs localm, not in the client container:

```bash
localm config allowed_hosts host.docker.internal
```

or start localm with `LOCALM_ALLOWED_HOSTS=host.docker.internal`, then restart
it. localm never accepts the name on its own.

Docker's documentation says `host.docker.internal` resolves to the host's
internal IP address (on Linux Docker Engine, add
`--add-host=host.docker.internal:host-gateway` to the client container). It does
not say that a service listening only on `127.0.0.1` is reachable that way, and
localm's own tests do not cover it, so if the client cannot connect at all,
bind localm past loopback (`-H 0.0.0.0`, which needs an API key) and point the
client at the key.

## What lives where

| Path | Contents |
|---|---|
| `/data` (volume, `LOCALM_HOME`) | models, settings, the API key (`auth.key`), TLS certificates (`tls/`), logs |
| `/opt/localm`, `/opt/venv`, `/opt/python` | localm (extras `coder`, `monitor`, `rag`) and its uv-managed Python 3.12; part of the image |
| `/usr/share/doc/localm/` | localm's `LICENSE` and `THIRD-PARTY-NOTICES.md`, which lists where the image keeps the license texts of everything else it contains |

The server runs as user `localm` (uid 10001). A named volume is owned by that user
automatically. For a bind mount, make the directory writable by uid 10001
(`chown 10001 <dir>`) or run with `--user`.

Session persistence defaults to privacy mode (nothing is saved) for chat and the
server, and to full mode for the coder, as on any other install. Change it with
`--mode` or in the settings.

## Updating

localm in a container is updated by pulling the newer image and recreating the
container; `/data` carries over. `localm update`, its rollback and repair, and
the GUI's Update now refuse inside the image, because a change made inside a
container is lost when the container is replaced.

## Certificate

The certificate is signed by a local CA created on first start under
`/data/tls/`. Clients either skip verification (`curl -k`) or trust the CA, which
the server hands out at `https://<host>:8642/localm-ca.crt`. The certificate
covers the names localm can find inside the container, so reaching the container
by another hostname shows a certificate warning even with the CA trusted. Put a
reverse proxy with your own certificate in front for a public name, or pass
`--tls-cert` and `--tls-key` with files mounted into the container.

A plain HTTP request to the port is answered with a redirect to HTTPS. To serve plain HTTP, for example behind a reverse proxy that terminates TLS, add
`--no-tls` after the image name:

```bash
docker run -d -v localm-data:/data -p 8642:8642 ghcr.io/matlan1/localm serve --no-tls
```

The API key is then sent in cleartext between the proxy and the container, so keep
that hop on a private network.

## Options

Arguments after the image name go to `localm serve`, and the server is always
started with `-H 0.0.0.0`. Any other first argument runs as a `localm` command
(`key`, `pull`, `doctor`, `list`, ...). `sh` and `bash` run that shell (add `-it` to
use it interactively).

- Another port inside the container: `-e LOCALM_CONTAINER_PORT=9000`, and publish
  that port.
- A specific model: `serve <model-name>`. A context size: `serve -c 8192`.
- `--insecure` serves without a key, to the whole network; use it only on an
  isolated network.
- `-e LOCALM_ALLOW_NO_GPU=1` lets a `cuda` or `cuda13` container start without a GPU
  (see [NVIDIA GPUs](#nvidia-gpus-cuda)).

The container reports `healthy` once the server answers.

## GPU

The CPU image runs on any host. The Vulkan image contains the Vulkan loader and
Mesa drivers; to use an AMD or Intel GPU, pass the render device through:

```bash
docker run -d --device /dev/dri -v localm-data:/data -p 8642:8642 ghcr.io/matlan1/localm:vulkan
```

If the render device on your host is restricted to a group, add that group with `--group-add`. The automated tests run the images on CPU-only runners, so GPU use is not covered
by them. `localm doctor` inside the container (`docker exec <container> localm
doctor`) reports which devices the runtime found.

### NVIDIA GPUs (CUDA)

The `cuda` and `cuda13` images carry the CUDA build of llama.cpp and the CUDA runtime
libraries (cudart, cuBLAS), so the host needs only the NVIDIA driver and the
[NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html).
No CUDA Toolkit is installed on the host or in the image.

```bash
docker run -d --gpus all -v localm-data:/data -p 8642:8642 ghcr.io/matlan1/localm:cuda
```

Pick the tag by GPU generation: `cuda` for every architecture before Blackwell,
`cuda13` for Blackwell (RTX 50-series, B100/B200). The host driver must support the
image's CUDA line: CUDA 12.4 or newer for `cuda`, CUDA 13.5 or newer for `cuda13`
(`nvidia-smi` prints the version the driver supports).

The image cannot be tested against a GPU while it is built, so the runtime is checked
when the container starts. Before serving, the container confirms that an NVIDIA GPU is
visible, that it matches the image's CUDA line, that the driver is new enough, and that
the CUDA runtime loads and registers a GPU device (a CPU-only registration does not count). If any of these fails, the
container prints the cause to its log and exits with status 3 instead of serving on the
CPU. The causes and their fixes:

| Message | Fix |
|---|---|
| `no NVIDIA GPU is visible` | Start with `--gpus all` and install the NVIDIA Container Toolkit. |
| `needs the cuda-13 runtime` / `Use the cuda13 image tag` | The GPU and the image tag do not match; use the tag the message names. |
| `the host driver ... supports CUDA` | Update the host NVIDIA driver. |
| `did not load` | The message carries the loader's error. |

To run an NVIDIA image without a GPU anyway (the server then does not use CUDA), add
`-e LOCALM_ALLOW_NO_GPU=1`. Commands other than serving (`key`, `pull`, `doctor`, ...)
never need a GPU. `docker exec <container> localm doctor` reports the CUDA runtime as
fetched without a GPU and repeats the same checks on the machine it runs on.

GPU use of these images is not verified by the project's automated tests, which run
without a GPU: they confirm that the CUDA build, the runtime libraries and the
start check are in each image and that the container refuses to serve without a GPU.

## Build it yourself

From the repository root (without `--build-arg BACKEND`, the image is the CPU one):

```bash
docker build --platform linux/amd64 -f docker/Dockerfile --build-arg BACKEND=cpu -t localm:cpu .
docker build --platform linux/amd64 -f docker/Dockerfile --build-arg BACKEND=vulkan -t localm:vulkan .
docker build --platform linux/amd64 -f docker/Dockerfile --build-arg BACKEND=cuda -t localm:cuda .
docker build --platform linux/amd64 -f docker/Dockerfile --build-arg BACKEND=cuda13 -t localm:cuda13 .
```

The CUDA builds download about 1 GB (the CUDA build of llama.cpp and NVIDIA's runtime
libraries from PyPI) and need no GPU on the build machine. Inside, they run
`localm setup-llama --backend cuda --cuda-line cuda-12` (or `cuda-13`), which fetches
the runtime for that CUDA line without checking the driver or loading it.

`bash docker/smoke-test.sh localm:cpu` runs the same checks the project's CI runs
on every image: it refuses to start without a key, `/v1/models` answers 401
without a key and 200 with it, the server runs as a non-root user, and the
container becomes healthy. For a `cuda` or `cuda13` image it also checks that the CUDA
runtime files are present for the right line, that the container refuses to serve
without a GPU, and that `localm doctor` reports the runtime as fetched without one.
