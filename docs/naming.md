# Reach LocaLM by name

When LocaLM listens on the network, other devices can open it by a name. You do not have to look up an address that changes. This is on
by default.

## In your home network

LocaLM announces itself as `localm.local`. On a phone or another computer in the same network, open:

```text
https://localm.local:8642/
```

Use the port that LocaLM prints if it is not 8642. Windows, macOS, iOS and Android find such names without setup. Linux needs Avahi
(`avahi-daemon`), which most desktops have.

If the name does not work, use the IP address that LocaLM prints below it. Some networks, for example guest Wi-Fi, block these names. If
another device already has the name, LocaLM does not announce it and writes a note to its log. Choose another name then.

### Change the name or turn it off

```bash
localm config mdns_name studio       # studio.local
localm config mdns_enabled false     # no name, only the IP address
```

Restart LocaLM afterwards. The same settings are **Network name (mDNS)** and **Advertise on the network (mDNS)** under
**Settings > Server & network** (Advanced view), with a **Restart server** button. The name can have letters, digits and hyphens.

## Over Tailscale

`localm.local` works only in your home network. In a [Tailscale](https://tailscale.com) network each computer has a name of its own,
such as `mybox.tailnet.ts.net`, if MagicDNS is on. LocaLM finds this name, adds it to its certificate and prints the address when it
starts.

To use the name `localm` there, rename this computer in Tailscale:

```bash
tailscale up --hostname=localm
```

This changes the name for everything you reach over Tailscale. LocaLM shows the command but never runs it.

## Your own name

If you gave this computer a name in your router or DNS, add it, or LocaLM answers `Host not allowed`:

```bash
localm config allowed_hosts llm.home.arpa
```

Restart LocaLM afterwards. Its own certificate does not cover this name, so browsers show a warning. See
[HTTPS and reverse proxies](tls.md) for a certificate of your own.

## What others can see

Everybody in the same network can see the name and address. The name gives no access: LocaLM still asks for a key and uses
[HTTPS](tls.md), unless you turned that off. When LocaLM listens only on this computer, it announces nothing.
