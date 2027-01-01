# SPDX-License-Identifier: AGPL-3.0-or-later
# Sourced by setup.sh and setup-gui.sh. use_system_proxy exports the proxy that the
# settings of macOS or of the Linux desktop name for the hosts setup downloads from, as
# HTTPS_PROXY, HTTP_PROXY and NO_PROXY (the person's own entries first, then the hosts the
# settings reach directly, which LOCALM_SETUP_DIRECT holds as well). It does
# nothing when a proxy variable is set already, every host is reached directly, or the
# system has given no answer after 15 seconds.
SETUP_HOSTS="github.com release-assets.githubusercontent.com releases.astral.sh pypi.org files.pythonhosted.org api.github.com snapshot.debian.org download.pytorch.org repo.amd.com huggingface.co"

mac_ways() {  # mac_ways [SCRIPT-FILE]  ->  "host proxy" per host; "script ADDRESS" when the settings name a script
  # shellcheck disable=SC2086
  osascript -l JavaScript - "${1:-}" $SETUP_HOSTS 2>/dev/null <<'JS'
ObjC.import('CFNetwork'); ObjC.import('Foundation')
const plain = object => ObjC.deepUnwrap(object)
function named(entry) {
  const kinds = {kCFProxyTypeHTTP: 'http', kCFProxyTypeHTTPS: 'http', kCFProxyTypeSOCKS: 'socks5h'}
  const kind = kinds[entry.kCFProxyTypeKey]
  const host = String(entry.kCFProxyHostNameKey), there = host.includes(':') && !host.startsWith('[') ? '[' + host + ']' : host
  return kind ? kind + '://' + there + ':' + entry.kCFProxyPortNumberKey : 'direct'
}
function run(argv) {
  const text = argv[0] ? $.NSString.stringWithContentsOfFileEncodingError(argv[0], 4, null) : null
  const settings = $.CFNetworkCopySystemProxySettings(), out = []
  for (const host of argv.slice(1)) {
    const url = $.NSURL.URLWithString('https://' + host + '/')
    const entries = ObjC.castRefToObject($.CFNetworkCopyProxiesForURL(url, settings)), listed = plain(entries)
    const at = listed.findIndex(e => e.kCFProxyTypeKey === 'kCFProxyTypeAutoConfigurationURL'), script = listed[at]
    if (script && !argv[0]) {
      return 'script ' + entries.objectAtIndex(at).objectForKey('kCFProxyAutoConfigurationURLKey').absoluteString.js
    }
    let found = listed.filter(e => e !== script)
    if (script && text && !text.isNil() && text.js.trim()) {
      const answer = $.CFNetworkCopyProxiesForAutoConfigurationScript(text, url, null)
      try { found = plain(ObjC.castRefToObject(answer)) || found } catch (e) {}
    }
    out.push(host + ' ' + (found.length ? named(found[0]) : 'direct'))
  }
  return out.join('\n')
}
JS
}

mac_proxies() {
  local found text
  found="$(mac_ways)"
  case "$found" in
    "script "*)
      text="$LIMIT_DIR/script"
      # A script that cannot be fetched leaves the file empty: the other settings count. Its
      # address goes to curl as input, as it can hold a name and password.
      printf 'url = "%s"\n' "$(printf '%s' "${found#script }" | tr -d '"\\\n')" \
        | curl -fsSL -m 10 --noproxy '*' -o "$text" -K - 2>/dev/null || : > "$text"
      found="$(mac_ways "$text")" ;;
  esac
  printf '%s\n' "$found"
}

linux_proxies() {
  # shellcheck disable=SC2086
  if command -v gjs >/dev/null 2>&1; then
    gjs -c "const r = imports.gi.Gio.ProxyResolver.get_default(); for (const h of ARGV) { let w = 'direct'; try { w = r.lookup('https://' + h + '/', null)[0]; } catch (e) {} print(h + ' ' + w); }" $SETUP_HOSTS 2>/dev/null
  elif command -v python3 >/dev/null 2>&1; then
    python3 - $SETUP_HOSTS 2>/dev/null <<'PY'
import ctypes as c, sys
lib = c.CDLL("libproxy.so.1")
lib.px_proxy_factory_new.restype = c.c_void_p
lib.px_proxy_factory_get_proxies.restype = c.POINTER(c.c_char_p)
lib.px_proxy_factory_get_proxies.argtypes = [c.c_void_p, c.c_char_p]
factory = lib.px_proxy_factory_new()
for host in sys.argv[1:]:
    ways = lib.px_proxy_factory_get_proxies(factory, f"https://{host}/".encode())
    print(host, ways[0].decode() if ways and ways[0] else "direct")
PY
  fi
}

end_tree() {  # end_tree PID  ->  ends the process and everything it started
  local child
  for child in $(pgrep -P "$1" 2>/dev/null); do end_tree "$child"; done
  kill -KILL "$1" 2>/dev/null || true
}

within_limit() {  # "$(within_limit SECONDS COMMAND...)"  ->  its output, or nothing when it takes longer
  # The command may keep files in $LIMIT_DIR, which is removed afterwards, also when setup is
  # stopped. The trap counts for the shell this runs in, so it is called inside "$( )" alone.
  local seconds="$1" pid left
  shift
  LIMIT_DIR="$(mktemp -d "${TMPDIR:-/tmp}/localm-proxy.XXXXXX")" || return 0
  "$@" > "$LIMIT_DIR/said" 2>/dev/null < /dev/null &
  pid=$!
  trap 'end_tree "$pid"; rm -rf "$LIMIT_DIR"; exit 130' INT TERM HUP
  left=$((seconds * 5))
  while kill -0 "$pid" 2>/dev/null && [ "$left" -gt 0 ]; do sleep 0.2; left=$((left - 1)); done
  if [ "$left" -gt 0 ]; then
    wait "$pid" 2>/dev/null || true
    cat "$LIMIT_DIR/said"
  else
    end_tree "$pid"
    wait "$pid" 2>/dev/null || true
  fi
  rm -rf "$LIMIT_DIR"
}

without_proxy_values() {  # passes its input on, with the value of every proxy variable replaced by "..."
  # curl cuts a long value short, and with a raw # / ? in the password it takes the name for the
  # host. Then only its error number is passed on.
  local text value account
  text="$(cat)"
  for value in "${HTTPS_PROXY:-}" "${https_proxy:-}" "${HTTP_PROXY:-}" "${http_proxy:-}" "${ALL_PROXY:-}" "${all_proxy:-}"; do
    [ -n "$value" ] || continue
    text="${text//"$value"/...}"
    account="${value#*://}"
    case "$account" in *@*) account="${account%@*}" ;; *) continue ;; esac
    case "$account" in *[#/?]*) ;; *) [ "${#value}" -gt 200 ] || continue ;; esac
    case "$text" in *"syntax in '...'"*) ;; *) text="$(printf '%s\n' "$text" | sed -n 's/^\(curl: ([0-9]*)\).*/\1 .../p')" ;; esac
  done
  printf '%s\n' "$text"
}

use_system_proxy() {
  [ -z "${HTTPS_PROXY:-}${https_proxy:-}${HTTP_PROXY:-}${http_proxy:-}${ALL_PROXY:-}${all_proxy:-}" ] || return 0
  local host way proxy="" direct="localhost,127.0.0.1,::1" found
  if [ "$(uname -s)" = Darwin ]; then found="$(within_limit 15 mac_proxies)"
  else found="$(within_limit 15 linux_proxies)"; fi
  while read -r host way; do
    # GNOME and libproxy say "socks" for a SOCKS 5 proxy; the proxy gets the names.
    case "$way" in socks://*|socks5://*) way="socks5h://${way#*://}" ;; esac
    case "$way" in
      http://*|https://*|socks*://*)
        printf '%s' "$way" | grep -Eq "^[a-z0-9]+://([A-Za-z0-9._~%!\$&'()*+,;=:@-]+@)?[][A-Za-z0-9._:-]+/?\$" || continue
        [ -n "$proxy" ] || proxy="${way%/}" ;;
      ?*) direct="$direct,$host" ;;
    esac
  done <<EOF
$found
EOF
  [ -n "$proxy" ] || return 0
  export HTTPS_PROXY="$proxy" HTTP_PROXY="$proxy" LOCALM_SETUP_PROXY=1 LOCALM_SETUP_DIRECT="$direct"
  NO_PROXY="${NO_PROXY:-${no_proxy:-}}"
  export NO_PROXY="${NO_PROXY:+$NO_PROXY,}$direct"
  # curl reads the lower-case name first.
  [ -z "${no_proxy:-}" ] || export no_proxy="$no_proxy,$direct"
  echo "  Downloading through the proxy of this computer: $(printf '%s' "$proxy" | sed 's#//.*@#//#')"
}
