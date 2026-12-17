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
    [string]$BindHost = "127.0.0.1",
    [switch]$NoOpen = $false,
    [switch]$Restart = $false
)

$ErrorActionPreference = "Stop"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8

$RootDir = Split-Path -Parent $MyInvocation.MyCommand.Definition
Set-Location $RootDir

if (-not (Get-Command "uv" -ErrorAction SilentlyContinue)) {
    Write-Host "[ERRO] O gerenciador 'uv' nao foi encontrado no PATH." -ForegroundColor Red
    Write-Host "       Instale em https://astral.sh/ ou execute .\start.bat para instalacao guiada." -ForegroundColor Yellow
    exit 1
}

$baseUrl = "http://localhost:$Port"

Write-Host "==============================================================" -ForegroundColor Cyan
Write-Host "   ARTEMIS — Interface Web & Ajuste Optico da Bancada         " -ForegroundColor Cyan
Write-Host "==============================================================" -ForegroundColor Cyan
Write-Host "  Showcase UI:       $baseUrl" -ForegroundColor Green
Write-Host "  Bancada / Foco:    $baseUrl/bench" -ForegroundColor Green
Write-Host "  Admin / Debug UI:  $baseUrl/admin" -ForegroundColor Magenta
Write-Host "  API Docs:          $baseUrl/docs" -ForegroundColor DarkGray
Write-Host "==============================================================" -ForegroundColor Cyan
Write-Host ""

$cliArgs = @("run", "python", "-m", "artemis", "ui", "--host", $BindHost, "--port", "$Port")
if ($NoOpen) {
    $cliArgs += "--no-open"
} else {
    $cliArgs += "--open"
}
if ($Restart) {
    $cliArgs += "--restart"
}

& uv @cliArgs
exit $LASTEXITCODE
