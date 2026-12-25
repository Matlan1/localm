// SPDX-License-Identifier: AGPL-3.0-or-later
// Loaded into the node process of the playwright driver (localm/browser/lookup.py).
// Every host name this process looks up is asked of LocaLM, which answers with the
// addresses a connection may be made to. No answer is "not found".
"use strict";
const [port, token] = (process.env.LOCALM_LOOKUP || "").split(":");
delete process.env.LOCALM_LOOKUP;
delete process.env.NODE_OPTIONS;
if (token) {
  const dns = require("dns");
  const net = require("net");
  // Questions for a host that is being asked for already share that answer: the
  // driver asks for IPv4 and for IPv6 at the same time.
  const asking = new Map();
  const ask = (host) => {
    if (!asking.has(host)) {
      asking.set(host, new Promise((resolve) => {
        let text = "";
        const socket = net.connect(Number(port), "127.0.0.1", () => socket.write(`${token} ${host}\n`));
        socket.on("data", (chunk) => { text += chunk; });
        socket.on("error", () => resolve([]));
        socket.on("close", () => resolve(text.split("\n").filter(Boolean)));
      }).finally(() => asking.delete(host)));
    }
    return asking.get(host);
  };
  const lookup = async (host, options) => {
    const want = typeof options === "object" && options ? options : { family: options };
    const family = Number(String(want.family || 0).replace("IPv", ""));
    const found = (await ask(host))
      .map((address) => ({ address, family: net.isIP(address) }))
      .filter((a) => a.family && (!family || a.family === family));
    if (!found.length) {
      throw Object.assign(new Error(`getaddrinfo ENOTFOUND ${host}`),
        { code: "ENOTFOUND", syscall: "getaddrinfo", hostname: host });
    }
    return want.all ? found : found[0];
  };
  dns.promises.lookup = lookup;
  dns.lookup = (host, options, callback) => {
    const done = typeof options === "function" ? options : callback;
    lookup(host, typeof options === "function" ? {} : options).then(
      (r) => (Array.isArray(r) ? done(null, r) : done(null, r.address, r.family)), done);
  };
}
