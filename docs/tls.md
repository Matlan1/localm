# HTTPS and reverse proxies

When LocaLM listens on the network it uses HTTPS. It makes its own certificate, so there is nothing to install on the server. On this
computer only (`127.0.0.1`) it uses plain HTTP and needs no certificate.

```bash
localm key generate                  # once; the network needs a key
localm gui -H 0.0.0.0                # the page and the API
localm serve MODEL -H 0.0.0.0        # only the API
```

LocaLM prints the addresses it can be reached at, for example `https://localm.local:8642/`. If you open one with `http://`, it sends
you to `https://`.

`-H` takes an address of this computer: `0.0.0.0` for all IPv4 addresses, `::` for IPv4 and IPv6, or one address.

## Trust the certificate on a device

Browsers do not know LocaLM's certificate, so they show a "not secure" warning until you trust it. You do this once per device. Without
it, a phone does not offer to install the app.

1. Open the `https://` address and continue past the warning.
2. On the page that asks for the key, tap **Install certificate**, or open `https://ADDRESS:8642/localm-ca.crt`.
3. Add the file:

| Browser or system | What to do |
|---|---|
| Chrome, Edge on Windows | Open the file and install it for the current user into "Trusted Root Certification Authorities". |
| Chrome, Edge on macOS | Open the file and confirm that you trust it for websites. |
| Chrome, Edge on Android | Download the file. In the phone's Settings, search for "CA certificate", choose **Install a certificate > CA certificate** and pick the file. The names differ between phones. |
| Firefox, any system | Firefox has its own list. Go to Settings > Privacy & Security > Certificates > View Certificates > Authorities > Import. Choose the file and tick "Trust this CA to identify websites". |
| iOS, iPadOS | Open the file. Install the profile under Settings > General > VPN & Device Management. Turn it on under Settings > General > About > Certificate Trust Settings. |

Command line programs can use the file too, for example `curl --cacert localm-ca.crt`.

## Which addresses the certificate covers

- `localhost`, this computer's name, and its name with `.local`
- its address in your home network, and the address you gave with `-H`
- the [network name](naming.md), `localm.local` unless you changed it
- its Tailscale name, if Tailscale is running

Another address or name shows a warning even on a device that trusts LocaLM. This can happen with an address from a VPN, and with the
`100.x.y.z` address of Tailscale. Use the Tailscale name.

## Use your own certificate

If you have a certificate for a real host name, give both files in PEM format:

```bash
localm gui -H 0.0.0.0 --tls-cert /path/to/server.crt --tls-key /path/to/server.key
```

## Turn HTTPS off

```bash
localm gui -H 0.0.0.0 --no-tls
```

Warning: your key and everything you write then cross the network readable. Use this only in a network you trust fully, or behind a
proxy that does the encryption.

## Change it on the page

These settings are under **Settings > Server & network** (Advanced view). Only the owner can change them, and they apply after
**Restart server**.

| Setting | Same as |
|---|---|
| **Bind address** (`bind_host`) | `-H` |
| **Encrypt network traffic (TLS)** (`tls_enabled`) | Off is `--no-tls` |
| **Custom TLS certificate (PEM)** and **Custom TLS private key (PEM)** (`tls_cert`, `tls_key`) | `--tls-cert`, `--tls-key` |

If your certificate cannot be loaded from the settings, LocaLM says so and uses its own. If it cannot listen on the address you set,
it [stays on this computer](security.md#when-localm-refuses-to-listen-on-the-network).

## Put a reverse proxy in front

You need this only for a real domain name with a certificate that every browser knows.

1. Set an API key first, before the proxy runs. Without one, chat and the other model functions answer everybody who reaches the
   proxy, and the page opens only on the computer LocaLM runs on.
2. Add the domain name, because LocaLM [answers only to names it knows](security.md#host-header-check-dns-rebinding).
3. Start LocaLM with `-H 127.0.0.1`, so that the proxy is the only way in, and with a fixed port. `-H` wins over a **Bind address** in
   the settings.

```bash
localm key generate
localm config allowed_hosts llm.example.com
localm config require_auth true                  # stay closed if the key is ever removed
localm serve MODEL -H 127.0.0.1 --port 8642      # or: localm gui -H 127.0.0.1 --port 8642
```

Check it from another device. This must answer `401`:

```bash
curl -i https://llm.example.com/v1/models
```

The API description at `/docs` and `/openapi.json` stays readable without a key. Block these paths in the proxy if you do not want that.

### Caddy

`Caddyfile`:

```text
llm.example.com {
    reverse_proxy 127.0.0.1:8642
}
```

Caddy gets a certificate for a public domain by itself. For a name that exists only in your network, add the line `tls internal`; each
device then has to trust Caddy's certificate.

### nginx

```nginx
server {
    listen 443 ssl;
    server_name llm.example.com;

    ssl_certificate     /etc/ssl/llm.example.com.crt;
    ssl_certificate_key /etc/ssl/llm.example.com.key;

    client_max_body_size 160m;

    location / {
        proxy_pass http://127.0.0.1:8642;
        proxy_http_version 1.1;
        proxy_set_header Host $host;
        proxy_set_header X-Forwarded-Proto $scheme;
        proxy_set_header Connection "";
        proxy_buffering off;
        proxy_read_timeout 600s;
    }
}
```

- `Host $host` is needed to sign in on the page. Without it LocaLM refuses every change with "Cross-origin request refused".
  If nginx listens on another port than 443, write `Host $http_host`, which keeps the port.
- `proxy_buffering off` lets answers appear word by word.
- `proxy_read_timeout` keeps long answers from being cut off.
- `client_max_body_size` allows large uploads. The nginx default is 1 MB.

LocaLM is made for a private network. Before you open it to the internet, read
[what it does not protect against](security.md#what-localm-does-not-protect-against).

## Renewal and the certificate authority

LocaLM has a small certificate authority (CA) of its own. It is what your devices trust, and it signs the server's certificate. Both
are in `<LOCALM_HOME>/tls/`, the `tls` folder of your [data folder](data.md).

- The server certificate is valid for two years. When LocaLM starts, it renews the certificate from about 30 days before the end, or
  if this computer has a new address or name. Your devices do not notice.
- The CA is issued for about 10 years. It is replaced only when it cannot be reused: in its last 30 days, or when its two files are gone.
  Every device then has to repeat the trust step.
- If the CA files are damaged or one of them is missing, a starting server makes a new CA and keeps the old files in an
  `old-<date>` folder. The page says so, and every device has to repeat the trust step.
- If the CA files cannot be read, LocaLM leaves them as they are, serves with a temporary certificate and says so on the page.
- A certificate of your own that is damaged, or gone when nobody typed the start, is not used: LocaLM serves with its own
  certificate and says so on the page. A typed command that names a file that is not there answers with that mistake.

To go back to the old CA, stop LocaLM and restore `ca.crt` and `ca.key`. To make a new one at any time:

```bash
localm tls regenerate-ca
```

This asks first and keeps the old files in an `old-ca-<date>` folder. If nothing else helps, stop LocaLM and delete
`<LOCALM_HOME>/tls/`. After either, start LocaLM again and trust the new certificate on every device.

Keep `ca.key` private. A device that trusts your CA accepts a certificate for any name signed with this file. It never leaves your
computer, and LocaLM limits it to your user account. If that is not possible, for example on a drive without permissions, LocaLM
writes a warning to its log.

When LocaLM calls itself on this computer and `ca.crt` is missing, it does not check the certificate.
