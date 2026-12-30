# SPDX-License-Identifier: AGPL-3.0-or-later
# Pure-PowerShell bug reporter: the no-Python fallback that report-issue.bat uses
# when localm will not start AND no Python is available (e.g. setup failed before
# uv provisioned one). It reads the proxy URL+token from localm/config.py, shows
# exactly what will be sent, and files an account-less GitHub issue via the proxy
# after you confirm. A failed or declined send is NEVER reported as success:
# it saves the report and points at the maintainer email. With localm's Network
# access off (LOCALM_NET_MODE, or net_mode in the data dir's config.json) nothing
# is sent unless you send that one report anyway (asked at a terminal, default no,
# or --send-anyway); when that setting cannot be read you are asked before
# anything is sent.
#
# Args (passed through by report-issue.bat): --summary --detail --log --yes
# --send-anyway
# No param()/[CmdletBinding()] on purpose: the --foo pass-through args must land in
# $args, which advanced-function binding would instead reject as unknown parameters.

$ErrorActionPreference = 'Stop'
# scripts/report_issue.ps1 -> repo root is two levels up.
$root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
$email = 'theilige@gmail.com'
$fence = '```'

# ---- parse the pass-through args ($args, not PowerShell -params) -----------
$summary = ''; $detail = ''; $logPath = ''; $yes = $false; $anyway = $false
for ($i = 0; $i -lt $args.Count; $i++) {
  switch ($args[$i]) {
    '--summary' { $i++; $summary = [string]$args[$i] }
    '--detail'  { $i++; $detail  = [string]$args[$i] }
    '--log'     { $i++; $logPath = [string]$args[$i] }
    '--yes'     { $yes = $true }
    '--send-anyway' { $anyway = $true }
  }
}

function Read-Proxy {
  $u = $env:LOCALM_BUGREPORT_URL; $t = $env:LOCALM_BUGREPORT_TOKEN
  $cfg = Join-Path $root 'localm\config.py'
  if (Test-Path -LiteralPath $cfg) {
    $text = Get-Content -Raw -LiteralPath $cfg
    if (-not $u -and $text -match '"bugreport_upload_url"\s*:\s*"([^"]+)"')   { $u = $Matches[1] }
    if (-not $t -and $text -match '"bugreport_upload_token"\s*:\s*"([^"]+)"') { $t = $Matches[1] }
  }
  $r = Read-HomeConfig
  if (-not $r[1] -and $r[0] -is [System.Management.Automation.PSCustomObject]) {
    foreach ($key in @('bugreport_upload_url', 'bugreport_upload_token')) {
      $prop = $r[0].PSObject.Properties | Where-Object { $_.Name -ceq $key } | Select-Object -First 1
      if ($prop -and $prop.Value -is [string]) {
        $v = $prop.Value.Trim()
        if ($key -eq 'bugreport_upload_url' -and -not $env:LOCALM_BUGREPORT_URL) { $u = $v }
        if ($key -eq 'bugreport_upload_token' -and -not $env:LOCALM_BUGREPORT_TOKEN) { $t = $v }
      }
    }
  }
  return @($u, $t)
}

# A copy of localm.config.NET_OFF_REMEDY. See test_the_reporters_copy_the_net_off_remedy.
$netOffRemedy = 'Turn it on in Settings > Server & network > Network access, or run: localm config net_mode ask'

# A path with a leading ~ resolved against the user's home, as Python's expanduser does.
function Expand-Home([string]$p) {
  if ($p -eq '~' -or $p.StartsWith('~/') -or $p.StartsWith('~\')) { return $HOME + $p.Substring(1) }
  return $p
}

# The data dir localm uses: LOCALM_HOME, else (in a clone) the first line of
# localm-home.cfg (a relative line taken relative to the clone), else the clone's
# home folder.
function Get-LocalmHome {
  if ($env:LOCALM_HOME -and $env:LOCALM_HOME.Trim()) { return (Expand-Home $env:LOCALM_HOME.Trim()) }
  $marker = Join-Path $root 'localm-home.cfg'
  if ((Test-Path -LiteralPath (Join-Path $root 'pyproject.toml') -PathType Leaf) -and
      (Test-Path -LiteralPath $marker -PathType Leaf)) {
    try {
      $line = Get-Content -LiteralPath $marker -Encoding UTF8 | Where-Object { $_.Trim() } | Select-Object -First 1
      if ($line) {
        $h = Expand-Home $line.Trim()
        if (-not [System.IO.Path]::IsPathRooted($h)) { $h = Join-Path $root $h }
        return $h
      }
    } catch { }
  }
  return (Join-Path $root 'home')
}

# True when $t is one JSON value in strict syntax (what Python's json module
# accepts without NaN), nested at most 512 levels: no comments, single quotes,
# bare names or trailing commas.
function Test-StrictJson([string]$t) {
  if ($t -match '[\x00-\x08\x0b\x0c\x0e-\x1f]') { return $false }
  $s = [regex]::Replace($t, '"(?:[^"\\\x00-\x1f]|\\(?:["\\/bfnrt]|u[0-9a-fA-F]{4}))*"', [string][char]1)
  if ($s.Contains('"')) { return $false }
  $s = [regex]::Replace($s, '-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?|true|false|null', [string][char]2)
  $s = [regex]::Replace($s, '[ \t\r\n]', '')
  $depth = 0
  foreach ($ch in $s.ToCharArray()) {
    if ($ch -eq '[' -or $ch -eq '{') { $depth++; if ($depth -gt 512) { return $false } }
    elseif ($ch -eq ']' -or $ch -eq '}') { $depth-- }
  }
  $v = '[\x01\x02\x03]'
  do {
    $prev = $s
    $s = [regex]::Replace($s, '\[(?:' + $v + '(?:,' + $v + ')*)?\]', [string][char]3)
    $s = [regex]::Replace($s, '\{(?:\x01:' + $v + '(?:,\x01:' + $v + ')*)?\}', [string][char]3)
  } while ($s -ne $prev)
  return ($s.Length -eq 1 -and [int][char]$s[0] -le 3 -and [int][char]$s[0] -ge 1)
}

# @(mode, why): mode is off, ask or allow as localm reads it (LOCALM_NET_MODE, else
# net_mode in the data dir's config.json, or its .bak when config.json is absent;
# an unset or unknown value, or a file that is not a JSON object, means ask), or
# unknown when neither file exists, or one is present and cannot be read the way
# localm reads it (strict UTF-8 JSON, with or without a BOM), where localm itself
# turns network access off.
function Read-HomeConfig {
  try {
    $main = Join-Path (Get-LocalmHome) 'config.json'
    $p = $null
    foreach ($c in @($main, "$main.bak")) {
      if (Test-Path -LiteralPath $c -PathType Leaf) { $p = $c; break }
    }
    if (-not $p) { return @($null, "$main does not exist") }
    $bytes = [System.IO.File]::ReadAllBytes($p)
    $start = 0
    if ($bytes.Length -ge 3 -and $bytes[0] -eq 0xEF -and $bytes[1] -eq 0xBB -and $bytes[2] -eq 0xBF) { $start = 3 }
    $raw = (New-Object System.Text.UTF8Encoding($false, $true)).GetString($bytes, $start, $bytes.Length - $start)
    if (-not (Test-StrictJson $raw)) { return @($null, "$p could not be read (not valid JSON)") }
    return @(($raw | ConvertFrom-Json), '')
  } catch {
    return @($null, "the setting could not be read ($($_.Exception.Message))")
  }
}

function Get-NetMode {
  $modes = @('off', 'ask', 'allow')
  $e = "$env:LOCALM_NET_MODE".Trim().ToLowerInvariant()
  if ($modes -contains $e) { return @($e, '') }
  $r = Read-HomeConfig
  if ($r[1]) { return @('unknown', $r[1]) }
  $cfg = $r[0]
  $m = 'ask'
  if ($cfg -is [System.Management.Automation.PSCustomObject]) {
    $prop = $cfg.PSObject.Properties | Where-Object { $_.Name -ceq 'net_mode' } | Select-Object -First 1
    if ($prop) { $m = "$($prop.Value)".Trim().ToLowerInvariant() }
  }
  if ($modes -notcontains $m) { $m = 'ask' }
  return @($m, '')
}

# The Anthropic, OpenAI and web search keys in the environment and in the data dir's
# model_source_credentials.json, longest first, those of 8 characters or more.
function Get-SavedKeys {
  $found = @($env:ANTHROPIC_API_KEY, $env:OPENAI_API_KEY, $env:TAVILY_API_KEY,
    $env:EXA_API_KEY, $env:KEENABLE_API_KEY, $env:BRAVE_API_KEY)
  try {
    $path = Join-Path (Get-LocalmHome) 'model_source_credentials.json'
    if (Test-Path -LiteralPath $path -PathType Leaf) {
      $data = Get-Content -LiteralPath $path -Raw -Encoding UTF8 -ErrorAction Stop | ConvertFrom-Json -ErrorAction Stop
      $found += @($data.anthropic_api_key, $data.openai_api_key, $data.tavily_api_key,
        $data.exa_api_key, $data.keenable_api_key, $data.brave_search_api_key)
    }
  } catch {
    Write-Warning 'The saved API keys could not be read, so they are not removed from this report.'
  }
  return @($found | Where-Object { $_ -is [string] } | ForEach-Object { $_.Trim() } |
    Where-Object { $_.Length -ge 8 } | Sort-Object -Property Length -Descending)
}

function Scrub([string]$t) {
  if (-not $t) { return $t }
  foreach ($k in $savedKeys) { $t = $t.Replace($k, '<redacted>') }
  # Mirror scripts/report_issue.py scrub() / localm/bugreport/scrub.py _scrub_secrets: strip
  # the account name from any home path AND obvious credentials, so nothing this
  # reporter files carries a username or a pasted secret. Every strip the Python
  # reporters apply is applied here too, in the same order: a fallback reporter that
  # scrubs LESS than the in-app one is the shape that leaks.
  $ic = [System.Text.RegularExpressions.RegexOptions]::IgnoreCase
  # The home folder itself (as given, forward-slash and doubled-backslash forms) becomes ~.
  $h = if ($env:USERPROFILE) { $env:USERPROFILE } else { $HOME }
  if ($h) {
    foreach ($v in @($h, $h.Replace('\', '/'), $h.Replace('\', '\\'))) {
      $t = [regex]::Replace($t, [regex]::Escape($v), '~', $ic)
    }
  }
  # Home-path username strip (Windows C:\Users\<name>, plus /home/ and /Users/ forms).
  # The Windows separator is one OR two backslashes, so a repr()'d or JSON-encoded path is matched too.
  $t = [regex]::Replace($t, '([A-Za-z]:(?:\\{1,2}|/)Users(?:\\{1,2}|/)|/home/|/Users/)[^\\/\r\n]+', '${1}<redacted>', $ic)
  # user:pass@ credentials in any URL-ish value (a comfy/searx/remote-server URL).
  $t = [regex]::Replace($t, '(://)[^/@\s]+@', '${1}<redacted>@')
  # Bearer tokens.
  $t = [regex]::Replace($t, '(?i)(bearer\s+)(?![A-Za-z0-9_-]+(?:\s*:|[ \t]*=[ \t]*[^=\s]))[A-Za-z0-9._~+/=\-]{8,}', '${1}<redacted>')
  # Credential-named assignments (a URL query parameter, a .env line, a shell line)
  # and pasted HTTP header lines. .NET ports of _QUERY_SECRET_RE / _AUTH_HEADER_RE /
  # _HEADER_SECRET_RE in localm/bugreport/scrub.py; the reasoning is documented there. Applied
  # in the same order as scripts/report_issue.py, so all three reporters agree.
  $t = [regex]::Replace($t, '(?i)((?:(?<=[?&])(?:api[_-]?key|key|token|secret|password|passwd|pwd|auth|access[_-]?token|sig|signature)|(?<![A-Za-z0-9])(?:api[_-]?key|token|secret|password|passwd|pwd|access[_-]?token|signature)|(?<=[A-Za-z0-9])[_-](?:api[_-]?key|token|secret|password|passwd|pwd|access[_-]?token|signature|key|auth|sig))[ \t]*=[ \t]*(?![ \t]))(?!(?<=(?-i:print_info: [A-Z]+(?: [A-Z]+)* token)[ \t]*=[ \t]*)\d+ '')(?![\"'']?(?:true|false|none|null|nil|yes|no|on|off|enabled|disabled|[01])[`\"''\)\]\}]{0,4}(?:[\s&#]|$))(?:\"[^\"\r\n]*\"?|''[^''\r\n]*''?|[^&\s#\"''\)\]\}]*)', '${1}<redacted>')
  $t = [regex]::Replace($t, '(?i)(authorization[\"'']?\s*:\s*)(?=\S)(?!<redacted>)(?![\"'']?(?:true|false|none|null|nil|yes|no|on|off|enabled|disabled|[01])[\"'']?\s*(?:[,}\]]|$))(?:[A-Za-z]?\"(?:[^\"\\\r\n]|\\.)*\"?|[A-Za-z]?''(?:[^''\\\r\n]|\\.)*''?|\[[^\]\r\n]*\]?|(?:(?:bearer|basic|digest|negotiate|ntlm|token|apikey)\s+|[A-Za-z][A-Za-z0-9_-]*[ \t]+(?=[^\s,]))?(?![A-Za-z0-9_-]+[\"'']?:(?:\s|$))(?:[A-Za-z][A-Za-z0-9_-]*[ \t]*=[ \t]*(?:\"(?:[^\"\\\r\n]|\\.)*\"?|\\\"(?:[^\"\\\r\n]|\\[^\"\r\n])*(?:\\\")?|[^\s,]*)|[^\s,]+)(?:,[ \t]*[A-Za-z][A-Za-z0-9_-]*[ \t]*=[ \t]*(?:\"(?:[^\"\\\r\n]|\\.)*\"?|\\\"(?:[^\"\\\r\n]|\\[^\"\r\n])*(?:\\\")?|[^\s,]*))*)', '${1}<redacted>')
  $t = [regex]::Replace($t, '(?i)((?:x-)?(?:api[_-]key|api[_-]token|auth[_-]token)\s*:\s*)(?:(?:bearer|basic|digest|negotiate|ntlm)\s+)?\S+', '${1}<redacted>')
  $t = [regex]::Replace($t, '(?i)((?<![A-Za-z0-9])(?:(?:password|passwd|x-subscription-token|ocp-apim-subscription-key)[ \t]*:[ \t]*(?=\S)|--api-key[ \t]+(?!--[a-z]|-[a-z](?!\S))(?=\S))(?!<redacted>))(?:"[^"\r\n]*"?|''[^''\r\n]*''?|\S+)', '${1}<redacted>')
  $t = [regex]::Replace($t, '(?i)((?<![A-Za-z0-9])(?:set-)?cookie[ \t]*:[ \t]*)(?!<redacted>)(?=\S)[^\r\n]+', '${1}<redacted>')
  # Credential-named JSON object keys ("api_key": "..."), .NET port of _JSON_SECRET_RE.
  $t = [regex]::Replace($t, '(?i)([\"''](?:(?:[A-Za-z0-9_-]*[_-])?(?:api[_-]?key|token|secret|password|passwd|pwd|access[_-]?token|signature)|[A-Za-z0-9_-]*[A-Za-z0-9][_-](?:key|auth|sig))[\"'']\s*:\s*)(?=\S)(?!<redacted>)(?![\"'']<redacted>[\"''](?=[\s,}\]]|$))(?!\s*[\"'']?(?:true|false|none|null|nil|yes|no|on|off|enabled|disabled|[01])[\"'']?\s*(?:[,}\]]|$))(?:[A-Za-z]?\"(?:[^\"\\\r\n]|\\.)*\"?|[A-Za-z]?''(?:[^''\\\r\n]|\\.)*''?|\[[^\]\r\n]*\]?|(?:(?:bearer|basic|digest|negotiate|ntlm)[ \t]+)?[^,}\]\s]*)', '${1}<redacted>')
  # OpenAI-style / localm API keys.
  $t = [regex]::Replace($t, '(?i)\b(?:sk|localm[_-]sk)-[A-Za-z0-9._\-]{12,}', '<redacted>')
  # Tokens that contain an email address, except the maintainer's ($email: ASCII, case-insensitive,
  # %40 read as @, edge single quotes and trailing periods set aside). Same pattern as _EMAIL_RE in localm/bugreport/scrub.py.
  $t = [regex]::Replace($t, '(?<![^\x00-\x20\x7f-\xa0\x22<>()\[\],;:/\\\x60=?&*])[^\x00-\x20\x7f-\xa0\x22<>()\[\],;:/\\\x60=?&*]*?[^@\x00-\x20\x7f-\xa0\x22<>()\[\],;:/\\\x60=?&*](?:@|%40)[^@.%+\x00-\x20\x7f-\xa0\x22<>()\[\],;:/\\\x60=?&*]+(?:\.[^@.%+\x00-\x20\x7f-\xa0\x22<>()\[\],;:/\\\x60=?&*]+)*\.[^\x00-\x40\x5b-\x60\x7b-\xa0]{2,}[^\x00-\x20\x7f-\xa0\x22<>()\[\],;:/\\\x60=?&*]*', [System.Text.RegularExpressions.MatchEvaluator]{ param($m) $v = $m.Value; $c = $v.TrimStart([char]39); $lead = $v.Substring(0, $v.Length - $c.Length); $c = $c.TrimEnd([char[]]@('.', [char]39)); $trail = $v.Substring($lead.Length + $c.Length); $a = $c.Replace('%40', '@'); if ($email -and $a -cmatch '^[\x00-\x7f]*$' -and [string]::Equals($a, $email, [System.StringComparison]::OrdinalIgnoreCase)) { $v } else { $lead + '<redacted-email>' + $trail } })
  # Machine names: a UNC path's machine name, a host under a local-network suffix (suffix kept), and
  # this machine's own names. Same patterns as _UNC_HOST_RE / _LAN_HOST_RE in localm/bugreport/scrub.py.
  $t = [regex]::Replace($t, '(?:(?<![^\s\x22\x27(\[{=,;|\x60<*])|(?<=[A-Za-z0-9_]{2}:))(\\{1,2}\\{1,2}(?:\?\\{1,2}UNC\\{1,2})?)(?!(?:wsl\$|wsl\.localhost|localhost)(?![A-Za-z0-9._$-]))[A-Za-z0-9][A-Za-z0-9._$-]*', '${1}<host>', $ic)
  $t = [regex]::Replace($t, '(?<![A-Za-z0-9._-])(?!(?:localm\.local|(?:host|gateway|kubernetes)\.docker\.internal)(?![A-Za-z0-9-]|\.[A-Za-z0-9]))[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.(local|lan|home\.arpa|internal|localdomain)(?![A-Za-z0-9(-]|\.[A-Za-z0-9])', '<host>.${1}', $ic)
  $hostNames = @()
  try { $hostNames += [System.Net.Dns]::GetHostName() } catch { }
  if ($env:COMPUTERNAME) { $hostNames += $env:COMPUTERNAME }
  $own = @{}
  foreach ($n in $hostNames) {
    $n = "$n".Trim().TrimEnd('.')
    if ($n) { $own[$n] = 1; $own[$n.Split('.')[0]] = 1 }
  }
  # Every name is replaced where it stands as a machine name (after // or @, before :<digit>, or as the
  # value of a host-like key); a name with a non-letter also everywhere else, as _scrub_own_names does.
  $keep = @($own.Keys | Where-Object { $_.Length -ge 3 -and $_.ToLower() -ne 'localhost' } | Sort-Object -Property @{ Expression = { $_.Length }; Descending = $true }, @{ Expression = { $_ } })
  $marked = @($keep | Where-Object { $_ -cnotmatch '^[A-Za-z]+$' })
  $words = $keep
  if ($marked.Count -gt 0) {
    $alt = ($marked | ForEach-Object { [regex]::Escape($_) }) -join '|'
    $t = [regex]::Replace($t, '(?<![A-Za-z0-9_./\\-])(?:' + $alt + ')(?![A-Za-z0-9_-]|[./\\][A-Za-z0-9_])', '<host>', $ic)
  }
  if ($words.Count -gt 0) {
    $alt = '(?:' + (($words | ForEach-Object { [regex]::Escape($_) }) -join '|') + ')'
    $end = '(?![A-Za-z0-9_-]|\.[A-Za-z0-9])'
    $t = [regex]::Replace($t, '(?:(?<=//)|(?<=@))' + $alt + $end, '<host>', $ic)
    $t = [regex]::Replace($t, '(?<![A-Za-z0-9_./\\@<-])' + $alt + '(?=:\d)', '<host>', $ic)
    $t = [regex]::Replace($t, '(?<![A-Za-z0-9_])((?:host|computer|machine|node|device|pc)(?:[ _-]?name)?["'']?[ \t]*[:=][ \t]*["'']?)' + $alt + $end, '${1}<host>', $ic)
  }
  return $t
}

# What Scrub removes before every other rule.
$savedKeys = Get-SavedKeys

Write-Host ''
Write-Host '  LocaLM - report a problem (PowerShell fallback; no Python found)'
Write-Host ''

# False when standard input is redirected or closed, as report_issue.py's
# stdin_is_interactive: then nothing is asked, and only --yes or --send-anyway sends.
$interactive = -not [Console]::IsInputRedirected

if (-not $summary -and $interactive) {
  try { $summary = Read-Host '  One line - what went wrong?' } catch { $summary = '' }
}
if (-not $detail -and $interactive) {
  try { $detail = Read-Host '  Any more detail (optional, Enter to skip)' } catch { $detail = '' }
}
if (-not $summary) { $summary = 'localm would not start' }

$os = [System.Environment]::OSVersion.VersionString
$body = "# localm bug report: $summary`n`n" +
        "## What happened`n$detail`n`n" +
        "## How it was filed`n- Filed via the standalone PowerShell reporter (no Python on this machine).`n`n" +
        "## Environment`n- OS: $os`n- PowerShell: $($PSVersionTable.PSVersion)"
# Headers of the debug-log records that carry chat content: the same markers as
# _CONTENT_MARKER_RES in localm/_log_digest.py. See
# test_powershell_content_marker_matches_every_log_digest_content_sample.
$contentMarker = '(?m)(?:raw model output:\s*$|\bmemory embed_one failed for |\bjobs web tool: \S+ \{|assembled chat prompt \(\d+ message\(s\)\):\s*$|raw completion prompt \(\d+ character\(s\), no chat template\):\s*$|chat completion reply \(finish_reason=\S+\):\s*$|\bmemory (?:auto-)?consolidate (?:prompt|response):\s*$|\bmemory consolidation: (?:evaluating candidate \[\d+/\d+\]: |decision for )|\brag index: |\brag extract identity: |\bjobs web tools: \[\(|^Grammar (?:still awaiting trigger after|triggered on) token -?\d+ \(`|^Grammar triggered on regex: \x27)'
# The lines of a record written as content (localm.content, every further line
# prefixed), which are cut from the log before it is checked and attached.
$contentRecords = '(?m)^(?:\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2},\d{3} \w+ +localm\.content: |  \|> ).*(?:\n|$)'

# The lines of $lines that fit in $room characters, in their order: errors and the
# lines under them first, newest first, then the rest, newest first.
function Select-LogLines([string[]]$lines, [int]$room) {
  for ($i = 0; $i -lt $lines.Count; $i++) {
    if ($lines[$i].Length -ge $room) { $lines[$i] = $lines[$i].Substring($lines[$i].Length - [int]($room / 2)) }
  }
  $isError = New-Object bool[] $lines.Count
  $inError = $false
  for ($i = 0; $i -lt $lines.Count; $i++) {
    if ($lines[$i] -match '^\d{4}-\d\d-\d\d [\d:,]+ ') { $inError = $lines[$i] -match '^\S+ \S+ +(ERROR|CRITICAL) ' }
    elseif ($lines[$i] -match '^Traceback |Error:|Exception:') { $inError = $true }
    $isError[$i] = $inError
  }
  $take = New-Object bool[] $lines.Count
  foreach ($errorsPass in $true, $false) {
    for ($i = $lines.Count - 1; $i -ge 0 -and $room -ge 0; $i--) {
      if ($isError[$i] -ne $errorsPass) { continue }
      $room -= $lines[$i].Length + 1
      if ($room -ge 0) { $take[$i] = $true }
    }
  }
  return ($(for ($i = 0; $i -lt $lines.Count; $i++) { if ($take[$i]) { $lines[$i] } }) -join "`n")
}

# A file as text, also while another program writes to it.
function Read-Log([string]$path) {
  $fs = [System.IO.File]::Open($path, 'Open', 'Read', 'ReadWrite')
  try {
    $sr = New-Object System.IO.StreamReader($fs, [System.Text.Encoding]::UTF8)
    try { return $sr.ReadToEnd() } finally { $sr.Dispose() }
  } finally { $fs.Dispose() }
}

# The text a setup step printed, made safe to publish: the localm folder becomes
# <localm>, other paths outside Windows keep only their last name, and every
# server outside the public list becomes <other server>. $context is more output
# of the same run; a server it names in an address is hidden in $t too.
function Shorten-SetupOutput([string]$t, [string]$root, [string]$context = '') {
  $ic = [System.Text.RegularExpressions.RegexOptions]::IgnoreCase
  # Lines uv broke are joined again, so a path split at a space is whole.
  $t = $t -replace "`r`n", "`n"
  $joined = New-Object System.Text.StringBuilder
  $open = $false; $first = $true
  foreach ($line in ($t -split "`n")) {
    if ($open -and $line -match '^ {3}' -and $line.Trim()) { [void]$joined.Append(' ').Append($line.Trim()); continue }
    $open = $line -cmatch '^(?:error: |  cause: |hint: )'
    if (-not $first) { [void]$joined.Append("`n") }
    [void]$joined.Append($line); $first = $false
  }
  $t = $joined.ToString()
  $t = [regex]::Replace($t, '(?<![\\/])[\\/]{2,}\?[\\/]+(UNC[\\/]+)?', [System.Text.RegularExpressions.MatchEvaluator]{ param($m)
      if ($m.Groups[1].Success) { '\\' } else { '' } }, $ic)
  $t = [regex]::Replace($t, 'file:/{2,}[^\s"''`<>)]+', [System.Text.RegularExpressions.MatchEvaluator]{ param($m)
      $p = $m.Value.Substring(5) -replace '^/+(?=[A-Za-z]:)', '' -replace '^////+', '//' -replace '^///(?!/)', '/'
      $p = [uri]::UnescapeDataString($p)
      # Backticks keep a path with spaces in one piece for the quoted-path rule.
      if ($p.Contains(' ')) { '`' + $p + '`' } else { $p } })
  $labels = @(@($root, '<localm>'), @($env:TEMP, '<temp>'), @($env:USERPROFILE, '~'))
  foreach ($pair in $labels) {
    $folder = $pair[0]
    if (-not $folder -or $folder.Length -le 3) { continue }
    foreach ($v in @($folder, $folder.Replace('\', '/'), $folder.Replace('\', '\\'))) {
      $t = [regex]::Replace($t, [regex]::Escape($v), $pair[1], $ic)
    }
  }
  # Every server outside the public list becomes <other server>.
  $public = 'pypi.org', 'files.pythonhosted.org', 'download.pytorch.org', 'download-r2.pytorch.org', 'github.com', 'objects.githubusercontent.com', 'release-assets.githubusercontent.com', 'huggingface.co', 'api.github.com', 'repo.amd.com', 'snapshot.debian.org'
  $loopback = 'localhost', '127.0.0.1', '::1'
  $other = '<other server>'
  $urlRe = '(?i)\b(?:git\+)?(?:https?|ssh|git|ftp|socks5h?)://[^\s"''`<>)]+'
  $addresses = New-Object System.Collections.Generic.List[string]
  # [uri] refuses a host that ends in the punctuation of its sentence.
  foreach ($m in [regex]::Matches($t + "`n" + $context, $urlRe)) { $addresses.Add($m.Value.TrimEnd('.', ',', ';', '}')) }
  foreach ($e in (Get-ChildItem env:)) {
    if ($e.Name -notmatch '(?i)^(?:(?:UV|PIP)_\w*(?:INDEX|LINKS)\w*|(?:https?|all)_proxy)$') { continue }
    foreach ($a in ($e.Value -split '\s+')) {
      $a = $a.Trim('"', "'", '<', '>')
      if ($a) { if ($a -notmatch '://') { $a = 'http://' + $a }; $addresses.Add($a) }
    }
  }
  $servers = @{}
  foreach ($a in $addresses) {
    # An IPv6 host is taken as written: [uri] spells it out in full.
    try { $h = if ($a -match '//(?:[^/\s]*@)?\[([^\]\s]+)\]') { $Matches[1] } else { ([uri]$a).Host } } catch { continue }
    # An address can end in the punctuation of its sentence, and a relative
    # folder setting parses as the server "." or "..".
    $h = ([string]$h).ToLower().TrimEnd('.', ',', ';', '}')
    if ($h -and $public -notcontains $h -and $loopback -notcontains $h) { $servers[$h] = $true }
  }
  $t = [regex]::Replace($t, $urlRe, [System.Text.RegularExpressions.MatchEvaluator]{ param($m)
      try { $u = [uri]$m.Value; $h = $u.Host.Trim('[', ']').ToLower() } catch { return $other }
      $scheme = $m.Value.Substring(0, $m.Value.IndexOf('://'))
      if ($public -contains $h) { $scheme + '://' + $h + $u.AbsolutePath }
      elseif ($loopback -contains $h) { $scheme + '://' + $h }
      else { $scheme + '://' + $other } })
  $t = [regex]::Replace($t, '(?<![\w.+-])[\w.+-]{1,64}@([A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+):(?!\d)[\w./~-]+', [System.Text.RegularExpressions.MatchEvaluator]{ param($m)
      if ($public -contains $m.Groups[1].Value.ToLower()) { $m.Value } else { $other } })
  $t = [regex]::Replace($t, '(?i)(lookup address information:\s*|tcp connect error:\s*|not valid for name [\\"'']*|DnsName\([\\"'']*)((?:\*\.)?[A-Za-z0-9_-]+(?:\.[A-Za-z0-9_-]+)+)(?::\d+)?', [System.Text.RegularExpressions.MatchEvaluator]{ param($m)
      if ($public -contains $m.Groups[2].Value.ToLower()) { $m.Value } else { $m.Groups[1].Value + $other } })
  # A one-word name that ends the line of a lookup or connect error.
  $t = [regex]::Replace($t, '(?im)((?:lookup address information|tcp connect error):[ \t]*)([A-Za-z0-9_-]+)(?::\d+)?(?=[ \t]*$)', [System.Text.RegularExpressions.MatchEvaluator]{ param($m)
      if ($loopback -contains $m.Groups[2].Value.ToLower()) { $m.Value } else { $m.Groups[1].Value + $other } })
  if ($servers.Count) {
    # One pass over the words, however many servers there are. A one-word name
    # is a server only with a port, or right before or after words that come
    # with a server's name.
    $whole = $t
    $t = [regex]::Replace($t, '(?<![\w.-])(\w(?:[\w.-]*\w)?)(:\d+(?![\w-]|\.\w))?', [System.Text.RegularExpressions.MatchEvaluator]{ param($m)
        $name = $m.Groups[1].Value
        if (-not $servers.ContainsKey($name)) { return $m.Value }
        if ($name.Contains('.') -or $m.Groups[2].Success) { return $other }
        foreach ($words in 'cannot find ', 'cannot reach ', 'address information: ', 'for name "', 'DnsName("') {
          if ($m.Index -ge $words.Length -and [string]::Compare($whole, $m.Index - $words.Length, $words, 0, $words.Length, [StringComparison]::OrdinalIgnoreCase) -eq 0) { return $other }
        }
        $end = $m.Index + $m.Length
        foreach ($words in ' did not answer', ' has a problem', ' refused access', ' does not have', ' has no version') {
          if ($whole.Length - $end -ge $words.Length -and [string]::Compare($whole, $end, $words, 0, $words.Length, [StringComparison]::OrdinalIgnoreCase) -eq 0) { return $other }
        }
        return $m.Value })
  }
  $t = [regex]::Replace($t, '(?<![\w.=<>~!+-])(?!127\.|0\.0\.0\.0)(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)(?::\d+)?(?![\w-]|\.\d)|\[(?!::1\])(?=[0-9A-Fa-f.%]*:[0-9A-Fa-f.%]*:)[0-9A-Fa-f:.%]+\](?::\d+)?', $other)
  # A name the word pattern cannot hold whole (combining marks) is replaced by itself.
  foreach ($h in @($servers.Keys)) {
    if (-not $h.Contains(':') -and $h -notmatch '^\w(?:[\w.-]*\w)?\z') {
      $t = [regex]::Replace($t, '(?<![\w.-])' + [regex]::Escape($h) + '(?![\w-]|\.\w)', $other, $ic)
    }
  }
  # An IPv6 address written without brackets, with whatever colon or port is
  # stuck to it; only a known server inside the run is replaced.
  if (@($servers.Keys) -match ':') { $t = [regex]::Replace($t, '(?<![0-9A-Fa-f:])(?=[0-9A-Fa-f]{0,4}:[0-9A-Fa-f]{0,4}:)[0-9A-Fa-f:]+(?:%\w+)?', [System.Text.RegularExpressions.MatchEvaluator]{ param($m)
      $token = $m.Value
      $lead = if ($token.StartsWith(':') -and -not $token.StartsWith('::')) { 1 } else { 0 }
      $body = $token.Substring($lead)
      $forms = New-Object System.Collections.Generic.List[string]
      $forms.Add($body)
      if ($body.EndsWith(':')) { $forms.Add($body.Substring(0, $body.Length - 1)) }
      $last = $forms[$forms.Count - 1]
      $at = $last.LastIndexOf(':')
      if ($at -gt 0 -and $last.Substring($at + 1) -match '^\d+\z') { $forms.Add($last.Substring(0, $at)) }
      foreach ($form in $forms) {
        if ($servers.ContainsKey($form)) { return $token.Substring(0, $lead) + $other + $body.Substring($form.Length) }
      }
      return $token }) }
  $leaf = [System.Text.RegularExpressions.MatchEvaluator]{ param($m)
      $path = $m.Value
      if ($path -match '^(?i)[`"'']?(?:[A-Z]:[\\/]+(?:Windows|Program Files)|/(?:usr|s?bin|lib(?:64)?|etc|opt)/)') { return $path }
      $quote = ''
      if ($path[0] -eq '"' -or $path[0] -eq '`' -or $path[0] -eq [char]39) { $quote = [string]$path[0]; $path = $path.Trim($path[0]) }
      $names = @($path.TrimEnd('\', '/', ':', ',', '.', ';', ')', ']', [char]39) -split '[\\/]+' | Where-Object { $_ })
      if ($names.Count -eq 1 -and ($path.StartsWith('\\') -or $path.StartsWith('//'))) { return $quote + '<host>' + $quote }
      $quote + '<folder>\' + $names[-1] + $quote }
  # Quoted paths first: a quote mark followed by a letter does not close one.
  $t = [regex]::Replace($t, '([`"''])(?:[A-Za-z]:[\\/]|\\\\|//|/|~[\\/])(?:(?!\1(?![A-Za-z]))[^\r\n]){0,1024}\1', $leaf)
  # A folder name may hold spaces when a separator follows it.
  return [regex]::Replace($t, '(?:(?<![A-Za-z0-9])[A-Za-z]:[\\/]+|(?<![A-Za-z0-9:/\\.>_-])(?:(?:\\\\+|//)(?=[^\\/\s"''`<>|])|/(?=[^\s/\"''`<>|:]+/)|~[\\/]))(?:[^\\/\r\n"`<>|:]*[^\\/\r\n"`<>|:\s][\\/]+)*[^\s"`<>|]*', $leaf)
}

$repo = Split-Path -Parent $PSScriptRoot
$failLog = Join-Path $repo '.localm-setup-failure.log'
if (Test-Path -LiteralPath $failLog) {
  try {
    $failed = (Scrub (Shorten-SetupOutput (Read-Log $failLog) $repo)).Trim()
    $room = [Math]::Max(1000, 59300 - $body.Length)
    if ($failed.Length -gt $room) { $failed = "(The beginning was cut to fit.)`n" + $failed.Substring($failed.Length - $room) }
  } catch {
    $failed = 'The output of the failed step was left out because it could not be read or cleaned.'
  }
  # The title and the detail can name the same servers and folders.
  try {
    $clean = Shorten-SetupOutput $summary $repo (Read-Log $failLog)
  } catch { $clean = 'localm would not start' }
  $body = $body.Replace("# localm bug report: $summary`n", "# localm bug report: $clean`n")
  $summary = $clean
  if ($detail) {
    try { $body = $body.Replace("## What happened`n$detail`n", "## What happened`n" + (Shorten-SetupOutput $detail $repo (Read-Log $failLog)) + "`n") }
    catch { $body = $body.Replace("## What happened`n$detail`n", "## What happened`nThe description was left out because it could not be cleaned.`n") }
  }
  $body = $body.Replace("## How it was filed", "## What the failed step printed`n$fence`n" + $failed + "`n$fence`n`n## How it was filed")
}

if ($logPath -and (Test-Path -LiteralPath $logPath)) {
  try {
    $log = Read-Log (Resolve-Path -LiteralPath $logPath).ProviderPath
    $log = $log -replace $contentRecords, ''
    if ($log -match $contentMarker) {
      $body += "`n`n## Log`nNo log was attached: it holds chat content, which a bug report never includes."
    } else {
      # The log gets the room the rest of the report leaves under the server's 60,000.
      $room = [Math]::Max(4000, 59500 - $body.Length)
      $tail = Select-LogLines ($log.TrimEnd() -split "\r?\n") $room
      if ($tail.Trim()) {
        $tail = Scrub $tail
        if ($tail.Length -gt $room) { $tail = $tail.Substring($tail.Length - $room) }
        $body += "`n`n## Recent log tail`n$fence`n" + $tail + "`n$fence"
      }
    }
  } catch {
    $body += "`n`n## Log`nNo log was attached: the log file could not be read."
  }
}
$body = Scrub $body

Write-Host ''
Write-Host '  ----- this is exactly what will be sent -----'
foreach ($ln in ($body -split "`n")) { Write-Host ('  ' + $ln) }
Write-Host '  ---------------------------------------------'
Write-Host ''

$stamp = Get-Date -Format 'yyyyMMdd-HHmmss'
function Save-Local {
  try {
    $dir = Join-Path $root 'home\bug-reports'
    New-Item -ItemType Directory -Force -Path $dir | Out-Null
    $p = Join-Path $dir "bug-$stamp.md"
    Set-Content -LiteralPath $p -Value $body -Encoding utf8
    return $p
  } catch { return $null }
}
function Exit-NotSent {
  $p = Save-Local
  if ($p) { Write-Host "  Not sent. Saved at $p - email it to $email if you change your mind." }
  else { Write-Host "  Not sent, and the report could not be saved. Copy it from above and email it to $email if you change your mind." }
  exit 0
}

$pair = Read-Proxy; $url = $pair[0]; $tok = $pair[1]
$becomesPublic = 'It will be public: anyone can read it on GitHub.'
$netMode = 'ask'; $netWhy = ''
if ($url) { $r = Get-NetMode; $netMode = $r[0]; $netWhy = $r[1] }
# A new install has no settings yet: the usual question, also with --yes.
if ($netMode -eq 'unknown' -and $interactive -and $netWhy -like '* does not exist') { $netMode = 'ask'; $yes = $false }
$sendAnywayEffect = 'Sending anyway makes one connection to the bug-report server to send this report only. Network access stays off.'
if ($netMode -eq 'off' -and $anyway) {
  Write-Host "  Network access is off; sending this report anyway (--send-anyway). $sendAnywayEffect"
} elseif ($netMode -eq 'off' -and $interactive -and -not $yes) {
  Write-Host "  Network access is off (net_mode=off), so the report was not sent. $netOffRemedy."
  Write-Host "  $sendAnywayEffect $becomesPublic"
  try { $ans = Read-Host '  Send this one report anyway? [y/N]' } catch { $ans = '' }
  if ($ans -notmatch '^\s*(y|yes)\s*$') {
    Exit-NotSent
  }
  $anyway = $true
} elseif ($netMode -eq 'off') {
  $p = Save-Local
  Write-Host "  Network access is off (net_mode=off), so the report was not sent. $netOffRemedy."
  Write-Host "  To send this one report anyway, run report-issue again with --send-anyway. $sendAnywayEffect"
  Write-Host "  The report is saved at $p; email it to $email if you prefer."
  exit 1
}
$send = $yes -or $anyway
if ($netMode -eq 'unknown' -and -not $anyway) {
  Write-Host "  localm's Network access setting could not be read: $netWhy. Sending connects to the bug-report server."
  if (-not $interactive) {
    $p = Save-Local
    Write-Host "  No one can confirm that here, so nothing was sent. The report is saved at $p; email it to $email."
    exit 1
  }
  Write-Host "  $becomesPublic"
  try { $ans = Read-Host '  Send it anyway? [y/N]' } catch { $ans = '' }
  if ($ans -notmatch '^\s*(y|yes)\s*$') {
    Exit-NotSent
  }
  $send = $true
}
if (-not $send) {
  if (-not $interactive) {
    # No one is here to confirm it: fail safe, same as a "no" answer, and
    # say so rather than sending a report nobody reviewed.
    $p = Save-Local
    Write-Host "  Not a terminal, so nothing was sent. Saved at $p."
    Write-Host "  Send it by running report-issue again, or email $email."
    exit 0
  }
  try {
    Write-Host "  Send this report so the problem can be fixed? $becomesPublic"
    $ans = Read-Host '  Type y to send, or press Enter to only save it. [y/N]'
    $send = $ans -match '^\s*(y|yes)\s*$'
  } catch {
    $send = $false
  }
}
if (-not $send) {
  Exit-NotSent
}

if (-not $url) {
  $p = Save-Local
  Write-Host "  No bug-report endpoint is configured. Saved at $p; email it to $email."
  exit 1
}

$headers = @{ 'Content-Type' = 'application/json'; 'User-Agent' = 'localm-report-issue' }
if ($tok) { $headers['X-Localm-Token'] = $tok }
# Scrub the title too: it becomes a PUBLIC GitHub issue title. The body is already
# scrubbed (above), so a raw title would leak the username/credential the preview
# banner claims is "exactly what will be sent" (HON-03, matching report_issue.py).
$payload = @{ title = (Scrub $summary); body = $body } | ConvertTo-Json -Depth 4
try {
  $resp = Invoke-RestMethod -Uri $url -Method Post -Headers $headers -Body $payload -TimeoutSec 20
  if ($resp -and $resp.filed -eq $false) { throw 'the server did not file the report' }
  Save-Local | Out-Null
  $link = $null; if ($resp -and $resp.url) { $link = $resp.url }
  if ($link) { Write-Host "  Sent to the maintainer. Thank you! Tracking issue: $link" }
  else       { Write-Host '  Sent to the maintainer. Thank you!' }
  exit 0
} catch {
  $p = Save-Local
  Write-Host "  Could not send it ($($_.Exception.Message)). Saved at $p - email it to $email instead."
  exit 1
}
