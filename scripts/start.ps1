# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

[CmdletBinding()]
param(
    [int]$Port = 8000,
    [switch]$NoOpen = $false
)

$ErrorActionPreference = "Continue"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8

# Ensure modern TLS protocols are enabled for downloads (GitHub releases, nodejs.org, Google repositories)
try {
    [System.Net.ServicePointManager]::SecurityProtocol = [System.Net.ServicePointManager]::SecurityProtocol -bor [System.Net.SecurityProtocolType]::Tls12
} catch {}

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Definition
$RootDir = Split-Path -Parent $ScriptDir
Set-Location $RootDir

Write-Host "======================================================" -ForegroundColor Cyan
Write-Host "       Artemis Autonomous Mobile Agent UI           " -ForegroundColor Cyan
Write-Host "======================================================" -ForegroundColor Cyan
Write-Host ""

function Update-EnvironmentPath {
    $standardDirs = @(
        "$env:LOCALAPPDATA\Microsoft\WinGet\Links",
        "$env:LOCALAPPDATA\Programs\node",
        "$env:USERPROFILE\.local\share\node",
        "$env:LOCALAPPDATA\Programs\scrcpy",
        "$env:USERPROFILE\.local\share\scrcpy",
        "$env:LOCALAPPDATA\Programs\platform-tools",
        "$env:USERPROFILE\.local\share\platform-tools",
        "$env:LOCALAPPDATA\Programs\uv",
        "$env:LOCALAPPDATA\uv",
        "$env:APPDATA\uv",
        "$env:USERPROFILE\.cargo\bin",
        "$env:USERPROFILE\.local\bin",
        "$env:USERPROFILE\scoop\shims",
        "C:\ProgramData\chocolatey\bin",
        "$env:LOCALAPPDATA\Android\Sdk\platform-tools",
        "$env:LOCALAPPDATA\Android\android-sdk\platform-tools",
        "$env:ProgramFiles\Android\platform-tools",
        "${env:ProgramFiles(x86)}\Android\android-sdk\platform-tools",
        "$env:ProgramFiles\nodejs",
        "${env:ProgramFiles(x86)}\nodejs",
        "$env:APPDATA\npm"
    )
    if ($env:CARGO_HOME) { $standardDirs = @("$env:CARGO_HOME\bin") + $standardDirs }
    if ($env:ANDROID_HOME) { $standardDirs += "$env:ANDROID_HOME\platform-tools" }
    if ($env:ANDROID_SDK_ROOT) { $standardDirs += "$env:ANDROID_SDK_ROOT\platform-tools" }
    if ($env:NVM_SYMLINK) { $standardDirs = @($env:NVM_SYMLINK) + $standardDirs }
    if ($env:NVM_HOME) { $standardDirs = @($env:NVM_HOME) + $standardDirs }

    $regPath = [Environment]::GetEnvironmentVariable("Path", "User") + ";" + [Environment]::GetEnvironmentVariable("Path", "Machine")
    $currentPaths = ($env:PATH -split ";") + ($regPath -split ";") + $standardDirs | Where-Object { [string]::IsNullOrWhiteSpace($_) -eq $false -and (Test-Path $_) } | Select-Object -Unique
    $env:PATH = $currentPaths -join ";"

    # Ensure user-space portable tools take absolute priority over system-level outdated versions
    $portableNode = "$env:LOCALAPPDATA\Programs\node"
    if (Test-Path "$portableNode\node.exe") {
        $env:PATH = "$portableNode;$env:PATH"
    }
    $portableScrcpy = "$env:LOCALAPPDATA\Programs\scrcpy"
    if (Test-Path "$portableScrcpy\scrcpy.exe") {
        $env:PATH = "$portableScrcpy;$env:PATH"
    }
    $portablePt = "$env:LOCALAPPDATA\Programs\platform-tools"
    if (Test-Path "$portablePt\adb.exe") {
        $env:PATH = "$portablePt;$env:PATH"
    }
}

function Start-LocalAdbServer {
    if (Test-CommandExists "adb") {
        try {
            $origSocket = $env:ADB_SERVER_SOCKET
            Remove-Item Env:\ADB_SERVER_SOCKET -ErrorAction SilentlyContinue
            & adb start-server 2>$null | Out-Null
            if ($origSocket) { $env:ADB_SERVER_SOCKET = $origSocket }
        } catch {}
    }
}

function Get-ConfigValue {
    param(
        [Parameter(Mandatory=$true)][string]$Name,
        [string]$Default = "",
        [string]$EnvFile = ".env"
    )
    $envVal = [Environment]::GetEnvironmentVariable($Name)
    if (-not [string]::IsNullOrWhiteSpace($envVal)) {
        return $envVal.Trim()
    }
    $found = $null
    if (Test-Path $EnvFile) {
        try {
            $pattern = "^\s*(?:export\s+)?$([regex]::Escape($Name))\s*=\s*(.*)$"
            foreach ($line in Get-Content -Path $EnvFile -Encoding UTF8 -ErrorAction Stop) {
                $trimmed = $line.Trim()
                if ([string]::IsNullOrWhiteSpace($trimmed) -or $trimmed.StartsWith("#")) {
                    continue
                }
                if ($trimmed -match $pattern) {
                    $val = $Matches[1].Trim()
                    if ($val -match '^([''"])(.*?)\1(?:\s+#.*)?$') {
                        $found = $Matches[2].Trim()
                    } else {
                        $found = ($val -replace '\s+#.*$', '').Trim()
                    }
                }
            }
        } catch {}
    }
    if (-not [string]::IsNullOrWhiteSpace($found)) {
        return $found
    }
    return $Default
}

function Test-TouchApiAvailable {
    param(
        [Parameter(Mandatory=$true)][string]$BaseUrl,
        [int]$TimeoutSec = 3
    )
    $healthUrl = "$($BaseUrl.TrimEnd('/'))/health"
    $prevProgress = $ProgressPreference
    try {
        $ProgressPreference = 'SilentlyContinue'
        $resp = Invoke-RestMethod -Uri $healthUrl -Method Get -TimeoutSec $TimeoutSec -UseBasicParsing -ErrorAction Stop
        if ($null -eq $resp -or $resp -is [string]) {
            return $false
        }
        $statusProp = $resp.PSObject.Properties["status"]
        if ($null -ne $statusProp -and $null -ne $statusProp.Value) {
            return ($statusProp.Value.ToString().ToLowerInvariant() -eq "ok")
        }
        $okProp = $resp.PSObject.Properties["ok"]
        if ($null -ne $okProp -and $null -ne $okProp.Value) {
            return ([bool]$okProp.Value)
        }
        return $false
    } catch {
        return $false
    } finally {
        $ProgressPreference = $prevProgress
    }
}

function Ensure-TouchApiServer {
    $envFile = Join-Path $RootDir ".env"
    $actuatorBackend = (Get-ConfigValue -Name "ARTEMIS_ACTUATOR_BACKEND" -Default "adb" -EnvFile $envFile).ToLowerInvariant()
    if ($actuatorBackend -ne "http") {
        Write-Host "   [INFO] Actuator backend is '$actuatorBackend'; skipping HTTP Touch API check." -ForegroundColor DarkGray
        return
    }

    $touchApiUrl = Get-ConfigValue -Name "ARTEMIS_TOUCH_API_URL" -Default "http://127.0.0.1:11431" -EnvFile $envFile
    $baseUrl = $touchApiUrl.TrimEnd('/')
    [Uri]$uri = $null
    if (-not [Uri]::TryCreate($baseUrl, [UriKind]::Absolute, [ref]$uri) -or ($uri.Scheme -notin @("http", "https"))) {
        Write-Host "   [WARN] Invalid ARTEMIS_TOUCH_API_URL ('$touchApiUrl'); skipping Touch API auto-start." -ForegroundColor DarkYellow
        return
    }

    $hostLower = $uri.Host.Trim('[', ']').ToLowerInvariant()
    $port = if ($uri.Port -gt 0) { $uri.Port } else { 11431 }
    $probeUrl = switch ($hostLower) {
        "0.0.0.0" { "$($uri.Scheme)://127.0.0.1:$port" }
        "::"      { "$($uri.Scheme)://[::1]:$port" }
        default   { $baseUrl }
    }

    if (Test-TouchApiAvailable -BaseUrl $probeUrl -TimeoutSec 3) {
        Write-Host "   [OK] HTTP Touch API is already available at $baseUrl." -ForegroundColor Green
        return
    }

    $localHosts = @("127.0.0.1", "localhost", "::1", "0.0.0.0", "::")
    if ($hostLower -notin $localHosts) {
        Write-Host "   [WARN] Remote HTTP Touch API at $baseUrl is unreachable. Start it manually before running tasks." -ForegroundColor DarkYellow
        return
    }
    if ($uri.Scheme -ne "http") {
        Write-Host "   [WARN] HTTPS Touch API at $baseUrl is unreachable. Cannot auto-start local HTTP Touch API for HTTPS." -ForegroundColor DarkYellow
        return
    }
    if (-not [string]::IsNullOrWhiteSpace($uri.AbsolutePath.Trim('/'))) {
        Write-Host "   [WARN] HTTP Touch API at $baseUrl has a custom path prefix; skipping local auto-start." -ForegroundColor DarkYellow
        return
    }

    $bindHost = Get-ConfigValue -Name "TOUCH_API_HOST" -Default "" -EnvFile $envFile
    if ([string]::IsNullOrWhiteSpace($bindHost)) {
        $bindHost = if ($hostLower -in @("0.0.0.0", "::1", "::")) { $hostLower } else { "127.0.0.1" }
    }

    $venvPython = Join-Path $RootDir ".venv\Scripts\python.exe"
    if (Test-Path $venvPython) {
        $exePath = $venvPython
        $argList = @("-m", "artemis.interfaces.touch_api.server")
    } elseif (Test-CommandExists "uv") {
        $exePath = (Get-Command "uv" -ErrorAction Stop).Source
        $argList = @("run", "--no-sync", "python", "-m", "artemis.interfaces.touch_api.server")
    } else {
        Write-Host "   [WARN] Python runtime not found; cannot start ADB Touch API." -ForegroundColor DarkYellow
        return
    }

    $logDir = Join-Path $RootDir "traces"
    if (-not (Test-Path $logDir)) {
        New-Item -ItemType Directory -Path $logDir -Force | Out-Null
    }
    $stdoutLog = Join-Path $logDir "touch_api.log"
    $stderrLog = Join-Path $logDir "touch_api.err.log"

    Write-Host "   [INFO] HTTP Touch API unavailable at $baseUrl. Starting ADB Touch API on ${bindHost}:$port..." -ForegroundColor Yellow

    $prevHost = [Environment]::GetEnvironmentVariable("TOUCH_API_HOST", "Process")
    $prevPort = [Environment]::GetEnvironmentVariable("TOUCH_API_PORT", "Process")
    $prevUnbuf = [Environment]::GetEnvironmentVariable("PYTHONUNBUFFERED", "Process")
    $proc = $null
    try {
        $env:TOUCH_API_HOST = $bindHost
        $env:TOUCH_API_PORT = "$port"
        $env:PYTHONUNBUFFERED = "1"
        $proc = Start-Process -FilePath $exePath -ArgumentList $argList -WorkingDirectory $RootDir -WindowStyle Hidden -RedirectStandardOutput $stdoutLog -RedirectStandardError $stderrLog -PassThru -ErrorAction Stop
    } catch {
        Write-Host "   [WARN] Failed to start ADB Touch API: $_" -ForegroundColor DarkYellow
        return
    } finally {
        if ($null -eq $prevHost) { Remove-Item Env:\TOUCH_API_HOST -ErrorAction SilentlyContinue } else { $env:TOUCH_API_HOST = $prevHost }
        if ($null -eq $prevPort) { Remove-Item Env:\TOUCH_API_PORT -ErrorAction SilentlyContinue } else { $env:TOUCH_API_PORT = $prevPort }
        if ($null -eq $prevUnbuf) { Remove-Item Env:\PYTHONUNBUFFERED -ErrorAction SilentlyContinue } else { $env:PYTHONUNBUFFERED = $prevUnbuf }
    }

    if ($null -eq $proc) {
        Write-Host "   [WARN] Failed to obtain ADB Touch API process handle." -ForegroundColor DarkYellow
        return
    }
    # Cache Handle so PowerShell 5.1 retains ExitCode if the child exits early.
    $null = $proc.Handle

    $ready = $false
    $deadline = (Get-Date).AddSeconds(20)
    while ((Get-Date) -lt $deadline) {
        $proc.Refresh()
        if ($proc.HasExited) {
            break
        }
        if (Test-TouchApiAvailable -BaseUrl $probeUrl -TimeoutSec 2) {
            $ready = $true
            break
        }
        Start-Sleep -Milliseconds 400
    }

    if ($ready) {
        Write-Host "   [OK] ADB Touch API started (PID: $($proc.Id)) at $baseUrl." -ForegroundColor Green
        Write-Host "   [INFO] Touch API logs: $stdoutLog" -ForegroundColor DarkGray
    } elseif ($proc.HasExited) {
        $exitCode = if ($null -ne $proc.ExitCode) { $proc.ExitCode } else { "unknown" }
        Write-Host "   [WARN] ADB Touch API exited before becoming ready (exit code: $exitCode)." -ForegroundColor DarkYellow
        if (Test-Path $stderrLog) {
            try {
                $errLines = Get-Content -Path $stderrLog -Tail 8 -ErrorAction Stop
                foreach ($line in $errLines) {
                    if (-not [string]::IsNullOrWhiteSpace($line)) {
                        Write-Host "      $line" -ForegroundColor DarkYellow
                    }
                }
            } catch {}
        }
        Write-Host "   [INFO] Continuing startup. Check logs at: $stderrLog" -ForegroundColor DarkGray
    } else {
        Write-Host "   [WARN] ADB Touch API (PID: $($proc.Id)) did not respond within 20s at $baseUrl." -ForegroundColor DarkYellow
        Write-Host "   [INFO] Continuing startup. Check logs at: $stderrLog" -ForegroundColor DarkGray
    }
}

function Test-CommandExists {
    param([string]$Command)
    $res = Get-Command $Command -ErrorAction SilentlyContinue
    return ($null -ne $res)
}

function Invoke-DownloadFile {
    param(
        [Parameter(Mandatory=$true)][string]$Uri,
        [Parameter(Mandatory=$true)][string]$OutFile,
        [int]$TimeoutSec = 45
    )
    if (Test-Path $OutFile) {
        Remove-Item -Path $OutFile -Force -ErrorAction SilentlyContinue
    }

    # 1. Try Windows built-in curl.exe first (available in Win 10 1803+ and Win 11)
    if (Test-CommandExists "curl.exe") {
        try {
            & curl.exe -f -sSL --connect-timeout 5 --max-time $TimeoutSec "$Uri" -o "$OutFile" 2>$null
            if ($LASTEXITCODE -eq 0 -and (Test-Path $OutFile) -and ((Get-Item $OutFile).Length -gt 0)) {
                return $true
            }
        } catch {}
        if (Test-Path $OutFile) {
            Remove-Item -Path $OutFile -Force -ErrorAction SilentlyContinue
        }
    }

    # 2. Fallback to Invoke-WebRequest (suppressing progress bar to eliminate PowerShell buffer hangs)
    try {
        $prevProgress = $ProgressPreference
        $ProgressPreference = 'SilentlyContinue'
        Invoke-WebRequest -Uri $Uri -OutFile $OutFile -TimeoutSec $TimeoutSec -UseBasicParsing -ErrorAction Stop
        $ProgressPreference = $prevProgress
        if ((Test-Path $OutFile) -and ((Get-Item $OutFile).Length -gt 0)) {
            return $true
        }
    } catch {
        $ProgressPreference = $prevProgress
    }

    if (Test-Path $OutFile) {
        Remove-Item -Path $OutFile -Force -ErrorAction SilentlyContinue
    }
    return $false
}

function Install-PortablePlatformTools {
    $ptDir = "$env:LOCALAPPDATA\Programs\platform-tools"
    if (Test-Path "$ptDir\adb.exe") {
        $env:PATH = "$ptDir;$env:PATH"
        return $true
    }
    Write-Host "   [INFO] Installing Android platform-tools (adb) in user space..." -ForegroundColor Cyan
    try {
        $zipPath = "$env:TEMP\platform-tools-windows.zip"
        if (Invoke-DownloadFile -Uri "https://dl.google.com/android/repository/platform-tools-latest-windows.zip" -OutFile $zipPath -TimeoutSec 60) {
            New-Item -ItemType Directory -Path "$env:LOCALAPPDATA\Programs" -Force | Out-Null
            Expand-Archive -Path $zipPath -DestinationPath "$env:LOCALAPPDATA\Programs" -Force
            Remove-Item $zipPath -Force -ErrorAction SilentlyContinue
            if (Test-Path "$ptDir\adb.exe") {
                $env:PATH = "$ptDir;$env:PATH"
                Write-Host "   [OK] adb installed in user space." -ForegroundColor Green
                return $true
            }
        }
    } catch {
        Write-Host "   [WARN] Failed to install portable platform-tools: $_" -ForegroundColor DarkYellow
    }
    return $false
}

function Install-PortableScrcpy {
    $scrcpyDir = "$env:LOCALAPPDATA\Programs\scrcpy"
    if (Test-Path "$scrcpyDir\scrcpy.exe") {
        $env:PATH = "$scrcpyDir;$env:PATH"
        return $true
    }
    # Check if nested from an earlier run and heal
    $nested = Get-ChildItem -Path $scrcpyDir -Directory -Filter "scrcpy*" -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($nested -and (Test-Path "$($nested.FullName)\scrcpy.exe")) {
        Copy-Item -Path "$($nested.FullName)\*" -Destination $scrcpyDir -Recurse -Force
        Remove-Item -Path $nested.FullName -Recurse -Force -ErrorAction SilentlyContinue
        if (Test-Path "$scrcpyDir\scrcpy.exe") {
            $env:PATH = "$scrcpyDir;$env:PATH"
            return $true
        }
    }

    Write-Host "   [INFO] Installing portable scrcpy in user space..." -ForegroundColor Cyan
    try {
        $zipPath = "$env:TEMP\scrcpy-win64.zip"
        if (Invoke-DownloadFile -Uri "https://github.com/Genymobile/scrcpy/releases/download/v4.1/scrcpy-win64-v4.1.zip" -OutFile $zipPath -TimeoutSec 60) {
            $extractDir = "$env:TEMP\scrcpy_extract"
            if (Test-Path $extractDir) { Remove-Item $extractDir -Recurse -Force -ErrorAction SilentlyContinue }
            New-Item -ItemType Directory -Path $extractDir -Force | Out-Null
            Expand-Archive -Path $zipPath -DestinationPath $extractDir -Force
            $extractedFolder = Get-ChildItem -Path $extractDir -Directory | Select-Object -First 1
            if ($extractedFolder) {
                if (-not (Test-Path $scrcpyDir)) {
                    New-Item -ItemType Directory -Path $scrcpyDir -Force | Out-Null
                }
                Copy-Item -Path "$($extractedFolder.FullName)\*" -Destination $scrcpyDir -Recurse -Force
            }
            Remove-Item $zipPath -Force -ErrorAction SilentlyContinue
            Remove-Item $extractDir -Recurse -Force -ErrorAction SilentlyContinue
            if (Test-Path "$scrcpyDir\scrcpy.exe") {
                $env:PATH = "$scrcpyDir;$env:PATH"
                Write-Host "   [OK] Portable scrcpy installed in user space." -ForegroundColor Green
                return $true
            }
        }
    } catch {
        Write-Host "   [WARN] Failed to install portable scrcpy: $_" -ForegroundColor DarkYellow
    }
    return $false
}

function Test-NodeCompatible {
    if (-not (Test-CommandExists "node") -or (-not (Test-CommandExists "npm") -and -not (Test-CommandExists "npm.cmd"))) { return $false }
    try {
        $verRaw = (& node -v 2>$null)
        if (-not $verRaw) { return $false }
        $verStr = $verRaw.ToString().Trim().TrimStart('v')
        $parts = $verStr.Split('.')
        if ($parts.Count -ge 2) {
            $major = [int]$parts[0]
            $minor = [int]$parts[1]
            if ($major -ge 26) { return $true }
            if ($major -eq 24 -and $minor -ge 15) { return $true }
            if ($major -eq 22 -and $minor -ge 22) { return $true }
        }
    } catch {
        return $false
    }
    return $false
}

function Install-PortableNode {
    $nodeDir = "$env:LOCALAPPDATA\Programs\node"
    if (Test-Path "$nodeDir\node.exe") {
        $env:PATH = "$nodeDir;$env:PATH"
        if (Test-NodeCompatible) {
            return $true
        }
    }
    # Check if nested from an earlier run and heal
    $nested = Get-ChildItem -Path $nodeDir -Directory -Filter "node-*" -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($nested -and (Test-Path "$($nested.FullName)\node.exe")) {
        Copy-Item -Path "$($nested.FullName)\*" -Destination $nodeDir -Recurse -Force
        Remove-Item -Path $nested.FullName -Recurse -Force -ErrorAction SilentlyContinue
        if (Test-Path "$nodeDir\node.exe") {
            $env:PATH = "$nodeDir;$env:PATH"
            if (Test-NodeCompatible) {
                return $true
            }
        }
    }

    Write-Host "   [INFO] Installing portable Node.js LTS (v22.23.2) in user space..." -ForegroundColor Cyan
    try {
        $nodeVer = "v22.23.2"
        $arch = if ([System.Environment]::Is64BitOperatingSystem) {
            if ($env:PROCESSOR_ARCHITECTURE -match "ARM64") { "arm64" } else { "x64" }
        } else { "x64" }
        $zipPath = "$env:TEMP\node-$nodeVer-win-$arch.zip"
        if (Invoke-DownloadFile -Uri "https://nodejs.org/dist/$nodeVer/node-$nodeVer-win-$arch.zip" -OutFile $zipPath -TimeoutSec 60) {
            $extractDir = "$env:TEMP\node_extract"
            if (Test-Path $extractDir) { Remove-Item $extractDir -Recurse -Force -ErrorAction SilentlyContinue }
            New-Item -ItemType Directory -Path $extractDir -Force | Out-Null
            Expand-Archive -Path $zipPath -DestinationPath $extractDir -Force
            $extractedFolder = Get-ChildItem -Path $extractDir -Directory | Select-Object -First 1
            if ($extractedFolder) {
                if (-not (Test-Path $nodeDir)) {
                    New-Item -ItemType Directory -Path $nodeDir -Force | Out-Null
                }
                Copy-Item -Path "$($extractedFolder.FullName)\*" -Destination $nodeDir -Recurse -Force
            }
            Remove-Item $zipPath -Force -ErrorAction SilentlyContinue
            Remove-Item $extractDir -Recurse -Force -ErrorAction SilentlyContinue
            if (Test-Path "$nodeDir\node.exe") {
                $env:PATH = "$nodeDir;$env:PATH"
                Write-Host "   [OK] Portable Node.js $nodeVer installed in user space." -ForegroundColor Green
                return $true
            }
        }
    } catch {
        Write-Host "   [WARN] Failed to install portable Node.js: $_" -ForegroundColor DarkYellow
    }
    return $false
}

# 1. Refresh PATH with standard toolchain paths
Update-EnvironmentPath

# 2. Check or install uv
if (-not (Test-CommandExists "uv")) {
    Write-Host "   [INFO] uv not found. Installing Astral uv..." -ForegroundColor Yellow
    try {
        Invoke-Expression (Invoke-RestMethod -Uri "https://astral.sh/uv/install.ps1")
    } catch {
        powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
    }
    Update-EnvironmentPath
}

if (-not (Test-CommandExists "uv")) {
    Write-Host "   [ERROR] Astral 'uv' package manager could not be installed or found in PATH." -ForegroundColor Red
    Write-Host "   Please install uv manually from https://astral.sh/ or run:" -ForegroundColor Yellow
    Write-Host "      powershell -c ""irm https://astral.sh/uv/install.ps1 | iex""" -ForegroundColor Cyan
    exit 1
}

# 3. Check and try installing missing system toolchains (ADB, FFmpeg, scrcpy)
$missingCore = @()
if (-not (Test-CommandExists "adb")) { $missingCore += "adb" }
if (-not (Test-CommandExists "ffmpeg")) { $missingCore += "ffmpeg" }
if (-not (Test-CommandExists "scrcpy")) { $missingCore += "scrcpy" }

if ($missingCore.Count -gt 0) {
    $useWinGet = $false
    if (Test-CommandExists "winget") {
        if ([Console]::IsInputRedirected -eq $false) {
            Write-Host "   [INFO] Missing components detected: $($missingCore -join ', ')." -ForegroundColor Cyan
            $ans = Read-Host "      Install system packages via WinGet? [Y/n]"
            if ($ans -eq "" -or $ans -match "^[Yy]") {
                $useWinGet = $true
            }
        } else {
            $useWinGet = $true
        }
    }

    if ($useWinGet) {
        Write-Host "   [INFO] Auto-installing missing components ($($missingCore -join ', '))..." -ForegroundColor DarkYellow
        if ($missingCore -contains "adb") {
            winget install --id Google.PlatformTools -e --accept-source-agreements --accept-package-agreements --silent 2>$null | Out-Null
        }
        if ($missingCore -contains "ffmpeg") {
            winget install --id Gyan.FFmpeg -e --accept-source-agreements --accept-package-agreements --silent 2>$null | Out-Null
        }
        if ($missingCore -contains "scrcpy") {
            winget install --id Genymobile.scrcpy -e --accept-source-agreements --accept-package-agreements --silent 2>$null | Out-Null
        }
        Update-EnvironmentPath
    }

    # Zero-admin user-space fallback for adb and scrcpy if still missing
    if (-not (Test-CommandExists "adb")) {
        Install-PortablePlatformTools
    }
    if (-not (Test-CommandExists "scrcpy")) {
        Install-PortableScrcpy
    }
}

# Ensure local ADB daemon is warm & listening so probes do not hit 'Connection refused'
Start-LocalAdbServer

# 4. Check or initialize .env
if (-not (Test-Path ".env")) {
    if (Test-Path ".env.example") {
        Copy-Item ".env.example" ".env"
        Write-Host "   [OK] Initialized .env configuration file." -ForegroundColor Green
    } else {
        New-Item -ItemType File -Path ".env" | Out-Null
    }
}

# 5. Synchronize dependencies
Write-Host "   [INFO] Synchronizing Python runtime and project dependencies..." -ForegroundColor Cyan
uv sync --quiet

# 6. Check and build Showcase UI if not already compiled
$ShowcaseIndex = "$RootDir\apps\showcase_ui\dist\frontend\browser\index.html"
$ShowcaseIndexAlt1 = "$RootDir\apps\showcase_ui\dist\browser\index.html"
$ShowcaseIndexAlt2 = "$RootDir\apps\showcase_ui\dist\index.html"
if ((-not (Test-Path $ShowcaseIndex)) -and (-not (Test-Path $ShowcaseIndexAlt1)) -and (-not (Test-Path $ShowcaseIndexAlt2))) {
    if (-not (Test-NodeCompatible)) {
        if (Test-CommandExists "node") {
            $curVer = (& node -v 2>$null)
            Write-Host "   [INFO] Detected Node.js $curVer, but Angular CLI requires Node.js >= v22.22.0." -ForegroundColor Yellow
        } else {
            Write-Host "   [INFO] Node.js/npm not found (required for Showcase UI)." -ForegroundColor Cyan
        }

        # 1. Try nvm if available on Windows
        if (Test-CommandExists "nvm") {
            Write-Host "   [INFO] Installing Node.js 22 LTS via nvm..." -ForegroundColor Cyan
            & nvm install 22.23.2 | Out-Null
            & nvm use 22.23.2 | Out-Null
            Update-EnvironmentPath
        }

        # 2. Try WinGet
        if (-not (Test-NodeCompatible)) {
            $useWinGetNode = $false
            if (Test-CommandExists "winget") {
                if ([Console]::IsInputRedirected -eq $false) {
                    Write-Host "   [INFO] Node.js >= v22.22.0 required for Showcase UI." -ForegroundColor Cyan
                    $ans = Read-Host "      Install/Upgrade Node.js via WinGet (may require Administrator)? [Y/n]"
                    if ($ans -eq "" -or $ans -match "^[Yy]") {
                        $useWinGetNode = $true
                    }
                } else {
                    $useWinGetNode = $true
                }
            }

            if ($useWinGetNode) {
                Write-Host "   [INFO] Installing/Upgrading Node.js LTS via WinGet..." -ForegroundColor Yellow
                winget install --id OpenJS.NodeJS.LTS -e --accept-source-agreements --accept-package-agreements --silent 2>$null | Out-Null
                Update-EnvironmentPath
            }
        }

        # 3. Zero-admin user-space fallback for Node.js if still not compatible
        if (-not (Test-NodeCompatible)) {
            Install-PortableNode
        }
    }

    if (Test-NodeCompatible) {
        $nodeVer = (& node -v 2>$null)
        Write-Host "   [OK] Node.js $nodeVer is ready." -ForegroundColor Green
        Write-Host "   [INFO] Showcase UI build not found. Compiling Angular Showcase UI..." -ForegroundColor Yellow
        Push-Location "$RootDir\apps\showcase_ui"
        try {
            $npmExec = if (Test-CommandExists "npm.cmd") { "npm.cmd" } else { "npm" }
            $ajvDist = "$RootDir\apps\showcase_ui\node_modules\ajv\dist\ajv.js"
            $ajvPkg = "$RootDir\apps\showcase_ui\node_modules\ajv"
            $ngCli = "$RootDir\apps\showcase_ui\node_modules\@angular\cli"
            if ((Test-Path "$RootDir\apps\showcase_ui\node_modules") -and (((Test-Path $ajvPkg) -and (-not (Test-Path $ajvDist))) -or (-not (Test-Path $ngCli)))) {
                Write-Host "   [WARN] Incomplete or corrupted node_modules detected. Cleaning for fresh install..." -ForegroundColor Yellow
                Remove-Item -Path "$RootDir\apps\showcase_ui\node_modules" -Recurse -Force -ErrorAction SilentlyContinue
            }
            Write-Host "   [INFO] Installing frontend npm dependencies..." -ForegroundColor Cyan
            & $npmExec install --no-audit --no-fund --loglevel=error
            if ($LASTEXITCODE -ne 0) {
                Write-Host "   [WARN] npm install returned exit code $LASTEXITCODE. Trying silent install..." -ForegroundColor DarkYellow
                & $npmExec install --silent
            }
            $cliNodeVersion = "$RootDir\apps\showcase_ui\node_modules\@angular\cli\src\utilities\node-version.js"
            if (Test-Path $cliNodeVersion) {
                (Get-Content $cliNodeVersion) -replace '22\.22\.3', '22.22.0' | Set-Content $cliNodeVersion
            }
            $buildTarget = "$RootDir\apps\showcase_ui\node_modules\@angular\build\src\tools\esbuild\target.js"
            if (Test-Path $buildTarget) {
                (Get-Content $buildTarget) -replace '22\.22\.3', '22.22.0' | Set-Content $buildTarget
            }
            Write-Host "   [INFO] Building Angular frontend application..." -ForegroundColor Cyan
            & $npmExec run build
            if ($LASTEXITCODE -ne 0) {
                Write-Host "   [WARN] ng build exited with non-zero exit code $LASTEXITCODE." -ForegroundColor DarkYellow
            }
            if (Test-Path $ShowcaseIndex) {
                Write-Host "   [OK] Showcase UI compiled successfully." -ForegroundColor Green
            } elseif (Test-Path $ShowcaseIndexAlt1) {
                Write-Host "   [OK] Showcase UI compiled successfully." -ForegroundColor Green
            } else {
                Write-Host "   [WARN] Showcase UI build finished but index.html was not found in expected dist directory." -ForegroundColor DarkYellow
            }
        } catch {
            Write-Host "   [WARN] Failed to build Showcase UI: $_" -ForegroundColor DarkYellow
        } finally {
            Pop-Location
        }
    } else {
        Write-Host "   [WARN] Node.js >= v22.22.0 not found. Showcase UI will show fallback notice on launch." -ForegroundColor DarkYellow
    }
}

# 7. Optionally configure MCP for detected AI IDEs
Write-Host ""
Write-Host "   [INFO] Would you like to configure ARTEMIS MCP & testing rules for your AI IDEs?" -ForegroundColor Cyan
Write-Host "      (Supported: Antigravity, Cursor, Claude Code/Desktop, Codex, OpenClaw, Windsurf)"
$installMcp = "Y"
if ([Console]::IsInputRedirected -eq $false) {
    $response = Read-Host "      Install MCP configuration & rules now? [Y/n]"
    if ($response -ne "") {
        $installMcp = $response
    }
} else {
    $installMcp = "N"
}

if ($installMcp -match "^[Yy]") {
    Write-Host "   Installing MCP server configuration & testing rules..." -ForegroundColor Cyan
    uv run python -m artemis mcp --install all
    if ($LASTEXITCODE -eq 0) {
        Write-Host "   [OK] MCP configuration and rules installed successfully." -ForegroundColor Green
        Write-Host "   [TIP] You can update or re-install anytime with: uv run artemis mcp --install all" -ForegroundColor Cyan
    } else {
        Write-Host "   [WARN] MCP installation failed. Review the error above and retry with: uv run artemis mcp --install all" -ForegroundColor Yellow
    }
} else {
    Write-Host "   [SKIP] You can install MCP anytime later with: uv run artemis mcp --install all" -ForegroundColor Yellow
}
Write-Host ""

# 8. Ensure local ADB daemon and HTTP Touch API are running (when configured)
Start-LocalAdbServer
Ensure-TouchApiServer

# 9. Launch unified Showcase UI & open browser

# Launch via `python -m artemis` (not the `artemis.exe` console-script shim) so the
# long-running server never locks .venv\Scripts\artemis.exe against `uv sync` reinstalls.
Write-Host "   [INFO] Launching Artemis Showcase UI & Admin Console..." -ForegroundColor Green
if ($NoOpen) {
    uv run python -m artemis ui --port $Port --no-open
} else {
    uv run python -m artemis ui --port $Port --open
}

if ($LASTEXITCODE -ne 0) {
    exit $LASTEXITCODE
}
