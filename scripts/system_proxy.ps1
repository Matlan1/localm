# SPDX-License-Identifier: AGPL-3.0-or-later
# Prints the proxy that the Windows settings name for the hosts setup downloads from, as
# lines NAME=VALUE for the environment: HTTPS_PROXY, HTTP_PROXY and, for hosts that the
# settings reach directly, NO_PROXY. Windows evaluates a proxy script itself. Prints
# nothing when every host is reached directly, when a proxy variable is set already, or when
# Windows has given no answer after 15 seconds.
if ($env:HTTPS_PROXY -or $env:HTTP_PROXY -or $env:ALL_PROXY) { exit 0 }
$asking = [PowerShell]::Create().AddScript({
    $hosts = 'github.com', 'release-assets.githubusercontent.com', 'releases.astral.sh', 'pypi.org',
             'files.pythonhosted.org', 'api.github.com', 'download.pytorch.org', 'repo.amd.com', 'huggingface.co'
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
        'HTTPS_PROXY=' + $proxy
        'HTTP_PROXY=' + $proxy
        'NO_PROXY=' + ($direct -join ',')
    }
})
$running = $asking.BeginInvoke()
if ($running.AsyncWaitHandle.WaitOne(15000)) {
    $asking.EndInvoke($running) | ForEach-Object { [Console]::Out.WriteLine($_) }
}
[Environment]::Exit(0)
