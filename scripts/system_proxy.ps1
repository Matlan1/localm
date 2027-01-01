# SPDX-License-Identifier: AGPL-3.0-or-later
# Without -Use: prints the proxy that the Windows settings name for the hosts setup
# downloads from, as lines NAME=VALUE for the environment: HTTPS_PROXY, HTTP_PROXY,
# NO_PROXY (the person's own entries first) and LOCALM_SETUP_DIRECT, the part of NO_PROXY
# that setup added. Windows evaluates a proxy script itself. Prints nothing when every host
# is reached directly, when a proxy variable is set already, or when Windows has given no
# answer after 15 seconds.
# With -Use, dot-sourced: the downloads of this PowerShell follow the person's proxy
# variable. A variable it cannot follow is left alone, and nothing is printed about it.
param([switch]$Use)

function Test-LeftOut([string]$Name) {
    foreach ($entry in ([string]$env:NO_PROXY).Split(', '.ToCharArray(), [StringSplitOptions]::RemoveEmptyEntries)) {
        $suffix = $entry.ToLowerInvariant().TrimStart('*').TrimStart('.')
        if ($entry -eq '*' -or ($suffix -and ($Name -eq $suffix -or $Name.EndsWith('.' + $suffix)))) { return $true }
    }
    return $false
}

if ($Use) {
    try {
        $value = @($env:HTTPS_PROXY, $env:ALL_PROXY) | Where-Object { $_ } | Select-Object -First 1
        if ($value -and -not $env:LOCALM_SETUP_PROXY -and -not (Test-LeftOut 'github.com')) {
            $place = $value -replace '^(?i)http://', ''
            $account = ''
            $at = $place.LastIndexOf('@')
            if ($at -ge 0) { $account = $place.Substring(0, $at); $place = $place.Substring($at + 1) }
            $place = $place.TrimEnd('/')
            if ($place -match '^([A-Za-z0-9._-]+|\[[0-9A-Fa-f:.]+\])(:\d{1,5})?$' -and $account -notmatch '^[A-Za-z][A-Za-z0-9+.-]*://') {
                $way = New-Object Net.WebProxy([Uri]('http://' + $place))
                if ($account) {
                    $parts = $account.Split(':', 2)
                    $word = ''
                    if ($parts.Count -gt 1) { $word = [Uri]::UnescapeDataString($parts[1]) }
                    $way.Credentials = New-Object Net.NetworkCredential([Uri]::UnescapeDataString($parts[0]), $word)
                }
                [Net.WebRequest]::DefaultWebProxy = $way
            }
        }
    } catch { }
    return
}

if ($env:HTTPS_PROXY -or $env:HTTP_PROXY -or $env:ALL_PROXY) { exit 0 }
$asking = [PowerShell]::Create().AddScript({
    $hosts = 'github.com', 'release-assets.githubusercontent.com', 'releases.astral.sh', 'pypi.org',
             'files.pythonhosted.org', 'api.github.com', 'download.pytorch.org', 'repo.amd.com',
             'stable.repo.amd.com', 'download.visualstudio.microsoft.com', 'huggingface.co'
    $settings = [Net.WebRequest]::GetSystemWebProxy()
    $proxy = $null
    $direct = @('localhost', '127.0.0.1', '::1')
    foreach ($name in $hosts) {
        $address = [Uri]('https://' + $name + '/')
        $way = $null
        if (-not $settings.IsBypassed($address)) { $way = $settings.GetProxy($address) }
        if ($way -and $way.Host -ne $name) {
            if (-not $proxy) { $proxy = $way.GetLeftPart([UriPartial]::Authority) }
        } else { $direct += $name }
    }
    if ($proxy -match '^https?://[A-Za-z0-9._:\[\]-]+$') {
        $direct = $direct -join ','
        'HTTPS_PROXY=' + $proxy
        'HTTP_PROXY=' + $proxy
        'LOCALM_SETUP_DIRECT=' + $direct
        if (-not $env:NO_PROXY) { 'NO_PROXY=' + $direct }
        elseif ($env:NO_PROXY -match '^[A-Za-z0-9._:/*, \[\]-]+$') { 'NO_PROXY=' + $env:NO_PROXY + ',' + $direct }
    }
})
$running = $asking.BeginInvoke()
if ($running.AsyncWaitHandle.WaitOne(15000)) {
    $asking.EndInvoke($running) | ForEach-Object { [Console]::Out.WriteLine($_) }
}
[Environment]::Exit(0)
