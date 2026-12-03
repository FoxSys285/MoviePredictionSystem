param(
    [ValidateRange(1024, 65535)][int]$Port = 8000,
    [switch]$NoBrowser,
    [switch]$Detached
)

$ErrorActionPreference = 'Stop'
$taskProjectRoot = (Resolve-Path -LiteralPath (Split-Path -Parent $PSScriptRoot)).Path
$taskFrontendRoot = Join-Path $taskProjectRoot 'frontend'
$taskPython = Join-Path $taskProjectRoot '.venv\Scripts\python.exe'
$taskCli = Join-Path $taskProjectRoot '.venv\Scripts\movie-rating.exe'
$taskArtifacts = Join-Path $taskProjectRoot 'artifacts'
$taskBaseUrl = "http://127.0.0.1:$Port"
$taskInstance = [guid]::NewGuid().ToString('N')
$taskServer = $null
$taskLaunchLock = $null
$taskReady = $false

function Find-NodeRuntime {
    # IDEs and Code Runner may inherit a PATH without Laragon or a recent install.
    # Look only in known installation locations; do not change the user's PATH.
    $candidateRoots = @(
        foreach ($name in @('npm.cmd', 'node.exe')) {
            foreach ($command in @(Get-Command $name -All -ErrorAction SilentlyContinue)) {
                Split-Path -Parent $command.Source
            }
        }
        foreach ($directory in @($env:MOVIE_NODE_DIR, $env:NODE_HOME, $env:NVM_SYMLINK)) {
            if ($directory) { $directory }
        }
        foreach ($directory in @($env:ProgramFiles, ${env:ProgramFiles(x86)}, $env:LOCALAPPDATA)) {
            if ($directory) {
                Join-Path $directory 'nodejs'
                Join-Path $directory 'Programs\nodejs'
            }
        }
        if ($env:NVM_HOME) {
            Get-ChildItem -LiteralPath $env:NVM_HOME -Directory -ErrorAction SilentlyContinue |
                Sort-Object Name -Descending | Select-Object -ExpandProperty FullName
        }
        foreach ($drive in @(Get-PSDrive -PSProvider FileSystem)) {
            $laragonNodeRoot = Join-Path $drive.Root 'laragon\bin\nodejs'
            Get-ChildItem -LiteralPath $laragonNodeRoot -Directory -ErrorAction SilentlyContinue |
                Sort-Object Name -Descending | Select-Object -ExpandProperty FullName
        }
    )
    $nodeCommand = Get-Command node.exe -ErrorAction SilentlyContinue
    foreach ($directory in @($candidateRoots | Select-Object -Unique)) {
        $nodePath = Join-Path $directory 'node.exe'
        $npmCliPath = Join-Path $directory 'node_modules\npm\bin\npm-cli.js'
        if (-not (Test-Path -LiteralPath $nodePath -PathType Leaf) -and $nodeCommand) {
            $nodePath = $nodeCommand.Source
        }
        if ((Test-Path -LiteralPath $nodePath -PathType Leaf) -and
            (Test-Path -LiteralPath $npmCliPath -PathType Leaf)) {
            return [pscustomobject]@{ Node = $nodePath; NpmCli = $npmCliPath }
        }
    }
    throw 'Cannot find Node.js with npm. Set MOVIE_NODE_DIR to its installation folder (containing node.exe and node_modules\npm), or install Node.js LTS and restart VS Code.'
}

function Get-PortListener {
    try {
        $connections = @(Get-NetTCPConnection -State Listen -LocalPort $Port -ErrorAction Stop)
        return @($connections | Select-Object -ExpandProperty OwningProcess -Unique)
    } catch {
        # Some non-elevated PowerShell sessions cannot query the TCP table through CIM.
        # Fall back to netstat so an access error is never mistaken for a free port.
        $netstat = Join-Path $env:SystemRoot 'System32\netstat.exe'
        if (-not (Test-Path -LiteralPath $netstat -PathType Leaf)) {
            throw "Cannot inspect TCP listeners for port ${Port}: $($_.Exception.Message)"
        }
        $lines = & $netstat -ano -p tcp 2>$null
        if ($LASTEXITCODE -ne 0) {
            throw "Cannot inspect TCP listeners for port $Port using netstat."
        }
        $listenPattern = '^\s*TCP\s+\S+:' + [regex]::Escape([string]$Port) +
            '\s+\S+\s+LISTENING\s+(?<pid>\d+)\s*$'
        $owners = foreach ($line in $lines) {
            if ($line -match $listenPattern) { [int]$Matches.pid }
        }
        return @($owners | Sort-Object -Unique)
    }
}

function Get-ProcessFamily([int]$ProcessNumber) {
    $seen = @{}
    for ($depth = 0; $depth -lt 8 -and $ProcessNumber -gt 0; $depth++) {
        if ($seen.ContainsKey($ProcessNumber)) { break }
        $seen[$ProcessNumber] = $true
        $entry = Get-CimInstance Win32_Process -Filter "ProcessId = $ProcessNumber"
        if (-not $entry) { break }
        $entry
        $ProcessNumber = [int]$entry.ParentProcessId
    }
}

function Test-ProjectServer([int]$ProcessNumber) {
    $manifestPath = Join-Path $taskArtifacts "last-launch-$Port.json"
    if (Test-Path -LiteralPath $manifestPath -PathType Leaf) {
        try {
            $manifest = Get-Content -LiteralPath $manifestPath -Raw | ConvertFrom-Json
            $sameProject = [string]::Equals(
                [string]$manifest.project_directory,
                $taskProjectRoot,
                [StringComparison]::OrdinalIgnoreCase
            )
            if ([int]$manifest.process_id -eq $ProcessNumber -and $sameProject) {
                $health = Invoke-RestMethod `
                    -Uri "$taskBaseUrl/api/v1/health?launch=$($manifest.server_instance)" `
                    -TimeoutSec 2 -Headers @{ 'Cache-Control' = 'no-cache' }
                if ($health.server_instance -eq $manifest.server_instance -and
                    [int]$health.process_id -eq $ProcessNumber) {
                    return $true
                }
            }
        } catch { }
    }

    try {
        $family = @(Get-ProcessFamily $ProcessNumber)
        if (-not $family.Count -or $family[0].CommandLine -notmatch
            '(movie_rating\.api\.app|movie-rating\.exe.*\bserve\b|movie_rating\.cli.*\bserve\b)') {
            return $false
        }
        foreach ($entry in $family) {
            $command = [string]$entry.CommandLine
            if ($command.IndexOf($taskPython, [StringComparison]::OrdinalIgnoreCase) -ge 0 -or
                $command.IndexOf($taskCli, [StringComparison]::OrdinalIgnoreCase) -ge 0) {
                return $true
            }
        }
    } catch { return $false }
    return $false
}

function Test-LaunchedProcessFamily([int]$ProcessNumber) {
    if ($ProcessNumber -eq $taskServer.Id) { return $true }
    try {
        $family = @(Get-ProcessFamily $ProcessNumber)
        return $family.ProcessId -contains $taskServer.Id
    } catch {
        return $false
    }
}

function Assert-ProjectPort {
    foreach ($processNumber in @(Get-PortListener)) {
        if (-not (Test-ProjectServer $processNumber)) {
            throw "Port $Port belongs to another application (PID $processNumber). Nothing was stopped."
        }
    }
}

function Stop-ProjectListener {
    Assert-ProjectPort
    foreach ($processNumber in @(Get-PortListener)) {
        Write-Host "Stopping the previous project server (PID $processNumber)..."
        Stop-Process -Id $processNumber -Force -ErrorAction Stop
    }
    for ($attempt = 0; $attempt -lt 30; $attempt++) {
        if (-not @(Get-PortListener).Count) { return }
        Start-Sleep -Milliseconds 200
    }
    throw "Port $Port did not become available. The browser was not opened."
}

function Stop-LaunchedServer {
    if (-not $taskServer) { return }
    foreach ($processNumber in @(Get-PortListener)) {
        # An older launcher must never stop a replacement launched later.
        if (Test-LaunchedProcessFamily $processNumber) {
            Stop-Process -Id $processNumber -Force -ErrorAction SilentlyContinue
        }
    }
    $taskServer.Refresh()
    if (-not $taskServer.HasExited) {
        Stop-Process -Id $taskServer.Id -Force -ErrorAction SilentlyContinue
    }
}

try {
    New-Item -ItemType Directory -Path $taskArtifacts -Force | Out-Null
    $lockPath = Join-Path $taskArtifacts "launch-$Port.lock"
    try {
        $taskLaunchLock = [IO.File]::Open($lockPath, 'OpenOrCreate', 'ReadWrite', 'None')
    } catch {
        throw 'Another launch is building or starting the project. Wait for it to finish.'
    }
    Assert-ProjectPort
    $taskPythonWorks = $false
    if (Test-Path -LiteralPath $taskPython) {
        try {
            & $taskPython -c 'import sys; sys.exit(0 if (3, 12) <= sys.version_info[:2] < (3, 14) else 1)' *> $null
            $taskPythonWorks = $LASTEXITCODE -eq 0
        } catch { }
    }
    $taskMultipartWorks = $false
    if ($taskPythonWorks -and (Test-Path -LiteralPath $taskCli)) {
        try {
            & $taskPython -c 'import multipart' *> $null
            $taskMultipartWorks = $LASTEXITCODE -eq 0
        } catch { }
    }
    if (-not $taskPythonWorks -or -not (Test-Path -LiteralPath $taskCli) -or
        -not $taskMultipartWorks) {
        & (Join-Path $PSScriptRoot 'setup.ps1')
        if ($LASTEXITCODE -ne 0) { throw 'Python environment setup failed.' }
    }
    $taskNodeRuntime = Find-NodeRuntime
    $taskNode = $taskNodeRuntime.Node
    $taskNpmCli = $taskNodeRuntime.NpmCli
    Write-Host "Node.js: $taskNode"
    try {
        & $taskNode --version | Out-Null
        if ($LASTEXITCODE -ne 0) { throw 'Node.js version check failed.' }
    } catch {
        # A readable executable can still be locked against execution by another
        # process. Use a project-local copy without stopping unrelated services.
        Write-Host 'Installed Node.js cannot start. Trying a project-local runtime...'
        $taskRuntimeRoot = Join-Path $taskArtifacts 'node-runtime'
        New-Item -ItemType Directory -Path $taskRuntimeRoot -Force | Out-Null
        $taskLocalNode = Join-Path $taskRuntimeRoot 'node.exe'
        Copy-Item -LiteralPath $taskNode -Destination $taskLocalNode -Force
        $taskNode = $taskLocalNode
        & $taskNode --version
        if ($LASTEXITCODE -ne 0) { throw 'The project-local Node.js runtime could not start. Repair the Node.js installation.' }
    }

    Write-Host "Project: $taskProjectRoot"
    Write-Host 'Building the latest frontend from this project...'
    $taskPreviousPath = $env:PATH
    Push-Location -LiteralPath $taskFrontendRoot
    try {
        $env:PATH = "$(Split-Path -Parent $taskNode);$taskPreviousPath"
        if (-not (Test-Path -LiteralPath 'node_modules')) {
            & $taskNode $taskNpmCli ci
            if ($LASTEXITCODE -ne 0) { throw 'npm ci failed.' }
        }
        & $taskNode $taskNpmCli run build
        if ($LASTEXITCODE -ne 0) { throw 'Frontend build failed. The previous server was left running.' }
    } finally {
        $env:PATH = $taskPreviousPath
        Pop-Location
    }

    $indexPath = Join-Path $taskFrontendRoot 'dist\index.html'
    $indexHtml = Get-Content -LiteralPath $indexPath -Raw -Encoding UTF8
    $bundleMatch = [regex]::Match($indexHtml, 'src="(/assets/[^" ]+\.js)"')
    if (-not $bundleMatch.Success) { throw 'Cannot identify the newly built frontend bundle.' }
    $bundle = $bundleMatch.Groups[1].Value
    Stop-ProjectListener

    $stdoutLog = Join-Path $taskArtifacts "server-$taskInstance.stdout.log"
    $stderrLog = Join-Path $taskArtifacts "server-$taskInstance.stderr.log"
    $previousInstance = $env:MOVIE_SERVER_INSTANCE
    try {
        $env:MOVIE_SERVER_INSTANCE = $taskInstance
        $taskServer = Start-Process -FilePath $taskPython -ArgumentList @(
            '-X', 'utf8', '-m', 'uvicorn', 'movie_rating.api.app:app',
            '--host', '127.0.0.1', '--port', "$Port"
        ) -WorkingDirectory $taskProjectRoot -WindowStyle Hidden -PassThru `
          -RedirectStandardOutput $stdoutLog -RedirectStandardError $stderrLog
    } finally { $env:MOVIE_SERVER_INSTANCE = $previousInstance }

    Write-Host 'Waiting up to 120 seconds for the API and frontend to become ready...'
    $deadline = [DateTime]::UtcNow.AddSeconds(120)
    while ([DateTime]::UtcNow -lt $deadline) {
        $taskServer.Refresh()
        if ($taskServer.HasExited) {
            $serverError = Get-Content -LiteralPath $stderrLog -Tail 12 -ErrorAction SilentlyContinue
            throw "The new server exited before becoming ready: $serverError"
        }
        try {
            $health = Invoke-RestMethod -Uri "$taskBaseUrl/api/v1/health?launch=$taskInstance" `
                -TimeoutSec 2 -Headers @{ 'Cache-Control' = 'no-cache' }
            if ($health.server_instance -eq $taskInstance) {
                $served = Invoke-WebRequest -UseBasicParsing -Uri "$taskBaseUrl/index.html?launch=$taskInstance" `
                    -TimeoutSec 2 -Headers @{ 'Cache-Control' = 'no-cache' }
                if (-not $served.Content.Contains($bundle)) {
                    throw 'Server is returning a different frontend bundle.'
                }
                $taskReady = $true
                break
            }
        } catch { }
        Start-Sleep -Milliseconds 250
    }
    if (-not $taskReady) { throw "The new server was not verified. Check $stderrLog" }

    $browserUrl = "$taskBaseUrl/gallery?launch=$taskInstance"
    [ordered]@{
        url = $browserUrl; server_instance = $taskInstance; frontend_bundle = $bundle
        process_id = $health.process_id; project_directory = $taskProjectRoot
        started_at = [DateTime]::UtcNow.ToString('o'); stderr_log = $stderrLog
    } | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $taskArtifacts "last-launch-$Port.json") -Encoding UTF8
    Write-Host "Verified server PID: $($health.process_id)"
    Write-Host "Verified frontend: $bundle"
    Write-Host "Ready: $browserUrl" -ForegroundColor Green
    $taskLaunchLock.Dispose()
    $taskLaunchLock = $null
    if (-not $NoBrowser) { Start-Process $browserUrl }
    if (-not $Detached) {
        Write-Host 'Keep this window open. Press Ctrl+C to stop this server.'
        while (-not $taskServer.HasExited) {
            Start-Sleep -Milliseconds 500
            $taskServer.Refresh()
        }
    }
} catch {
    Write-Host "[ERROR] $($_.Exception.Message)" -ForegroundColor Red
    exit 1
} finally {
    if ($taskLaunchLock) { $taskLaunchLock.Dispose() }
    if (-not $Detached -or -not $taskReady) { Stop-LaunchedServer }
}
