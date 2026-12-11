# cllm one-line installer (Windows PowerShell):
#   powershell -ExecutionPolicy ByPass -c "irm https://raw.githubusercontent.com/Microck/cllm/main/install.ps1 | iex"
# Installs uv if needed (it brings its own Python), then cllm as an isolated tool: `cllm` and `claude-cllm`.
# Run from a checkout (.\install.ps1 or install.bat) it installs that checkout instead. Never launches a Kaggle GPU.
# Already have Python? `pipx install cllm-gateway` or `uv tool install cllm-gateway` does the same.
# "Continue", not "Stop": uv prints progress on stderr, which Windows PowerShell 5.1 would turn into a terminating
# error. Native commands are checked through $LASTEXITCODE instead.
$ErrorActionPreference = "Continue"

if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
    Write-Host "cllm: installing uv (https://docs.astral.sh/uv/) ..."
    powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
    $env:Path = "$env:USERPROFILE\.local\bin;$env:Path"
}

$here = $null
if ($PSScriptRoot) { $here = $PSScriptRoot }
$pyproject = if ($here) { Join-Path $here "pyproject.toml" } else { $null }

if ($pyproject -and (Test-Path $pyproject) -and (Select-String -Path $pyproject -Pattern '^name = "cllm-gateway"' -Quiet)) {
    Write-Host "cllm: installing from this checkout: $here"
    uv tool install --force --editable "$here"
} else {
    $src = if ($env:CLLM_SOURCE) { $env:CLLM_SOURCE } else { "cllm-gateway" }
    Write-Host "cllm: installing $src ..."
    uv tool install --force $src
    if ($LASTEXITCODE -ne 0) { uv tool install --force "git+https://github.com/Microck/cllm" }
}
if ($LASTEXITCODE -ne 0) { Write-Host "cllm: installation failed (see the messages above)."; exit 1 }
if (-not $env:CLLM_NO_MODIFY_PATH) { uv tool update-shell 2>$null | Out-Null }

Write-Host ""
Write-Host "cllm is installed. In a new terminal:"
Write-Host ""
Write-Host "  cllm init        # choose Colab or Kaggle and write the config"
Write-Host "  cllm serve       # start the local relay on http://127.0.0.1:8080"
Write-Host "  cllm connect     # point Claude Code, opencode and other tools at it"
Write-Host "  claude-cllm      # Claude Code on it"
Write-Host "  cllm update      # upgrade when a new version is out"
