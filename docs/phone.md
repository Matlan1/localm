# Use LocaLM on your phone

Your phone can open the page that runs on your computer and keep it as an app. There is no app to download from a store, and no
LocaLM server in between: the phone talks to your computer.

You need LocaLM on a computer that is switched on, and the phone in the same Wi-Fi. For other places see
[Away from home](#away-from-home).

## 1. Set a key

Your phone needs a key, because everyone in your network could connect otherwise. In a terminal:

```bash
localm key generate
```

On the page: open **Settings > Security > Keys & devices**, type a name such as `phone`, press **Companion**, then **Create & show QR**.
Copy the key; it is shown once. The first key also makes an owner key and signs this browser in with it.

## 2. Let LocaLM listen on the network

Choose one way:

- **Terminal:** stop LocaLM, then run `localm gui -H 0.0.0.0`.
- **Page:** set **Settings > Server & network > Bind address** to `0.0.0.0`, save, and press **Restart server**. If the
  page does not come back by itself, reload it. It then uses `https`, so a browser on the computer also warns about the certificate.
  Continue to the page, and enter your key if it asks.
- **Launcher:** after step 1, [stop LocaLM](native-app.md#close-reopen-and-stop) and close the launcher if it is open. Open it again.
  Its key field must show your key, because **Launch** saves what is in it. Tick **Expose on the network
  (0.0.0.0, HTTPS)** and press **Launch**.

Windows may ask whether Python or LocaLM may use the network. Allow it for private networks. If you refused, allow it under
**Windows Security > Firewall & network protection > Allow an app through firewall**.

## 3. Open the address on the phone

LocaLM prints its addresses when it starts. Open the first one in the phone's browser:

```text
https://localm.local:8642/
```

If the name does not work, use the address with numbers. It is also shown under **Settings > Server & network > Companion app**. With
`localm gui -H 0.0.0.0 --qr`, the terminal shows a QR code of the address (experimental).

The browser warns that the connection is not secure, because it does not know LocaLM's certificate. Continue to the page and tap
**Install certificate**. The steps for each system are in [Trust the certificate on a device](tls.md#trust-the-certificate-on-a-device).
You do this once.

## 4. Sign in

On the phone, type the key, or tap **Scan QR code** and point the camera at a code on the computer:

| Code on the computer | What the phone may do |
|---|---|
| **Settings > Server & network > Companion app** | Everything. This is the owner key. |
| **Settings > Security > Keys & devices**, then **Create & show QR** | Only what you ticked. The **Companion** preset allows chat, media, voice, Knowledge and web search. |

Use a limited key if other people use the phone. You can revoke it later without changing anything else. With **Knowledge (RAG)** ticked,
it can search all your collections; untick it if the phone's user should not see them.

The phone keeps a login, not the key. It asks for the key again after 30 days without use.

## 5. Install it as an app

- **Android:** open the browser menu and choose **Install app** or **Add to Home screen**.
- **iPhone, iPad:** in Safari, tap **Share**, then **Add to Home Screen**.

If the browser does not offer it, the certificate is not trusted yet.

## Away from home

Use a private network such as [Tailscale](https://tailscale.com). You do not need a domain or changes in your router.

1. Install Tailscale on the computer and on the phone, and sign in to the same account.
2. Start LocaLM as in step 2.
3. On the phone, open the Tailscale address that LocaLM prints, for example `https://mybox.tailnet.ts.net:8642/`. Then trust the
   certificate and sign in as above.

### Without the certificate step

Tailscale can give the page a certificate that phones already trust. LocaLM then stays on this computer only, so set the key first
(step 1). Stop LocaLM if it is running, and replace the name with the one Tailscale shows for your computer:

```bash
localm config allowed_hosts mybox.tailnet.ts.net
localm gui -H 127.0.0.1 --port 8642
tailscale serve --bg 8642          # in a second terminal
```

Open `https://mybox.tailnet.ts.net/` on the phone. `tailscale serve reset` ends it.

### Other ways

Do not open a port in your router for LocaLM, and leave UPnP off. If you need a public address, use a
[reverse proxy](tls.md#put-a-reverse-proxy-in-front).

## If it does not work

| What you see | What to do |
|---|---|
| The address does not open | Check that both devices are in the same Wi-Fi, that LocaLM listens on `0.0.0.0`, and that the computer's firewall allows it (step 2). |
| Only `127.0.0.1` is shown | LocaLM is still on this computer only. The **Companion app** card says why, for example a missing key. |
| `Host not allowed` | You used a name LocaLM does not know. Add it to **Settings > Server & network > Allowed host names** (Advanced view) and restart. |
| The warning comes back | The address is not in the certificate. Use the name or address that LocaLM prints. |
| `localm` refuses to start | There is no owner key, or it is shorter than 8 characters. Go back to step 1. |

Whoever has the owner key can also use the coding agent, which runs commands on your computer. [Security](security.md) explains keys
and their limits.
