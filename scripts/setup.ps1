param(
  [string]$TorchIndex = "cu128",
  [string]$Python = ""
)

$ErrorActionPreference = "Stop"
Set-Location (Join-Path $PSScriptRoot "..")
$Venv = ".venv"

function Run($exe, $arguments) {
  & $exe @arguments
  if ($LASTEXITCODE -ne 0) { throw "Falló: $exe $($arguments -join ' ')" }
}

$candidates = @()
if ($Python) { $candidates += ,($Python -split ' ') }
else { $candidates += ,@("py","-3.11"), @("py","-3.12"), @("py","-3.10"), @("py","-3.13"), @("python") }

$base = $null
foreach ($c in $candidates) {
  try {
    $exe = $c[0]; $rest = @(); if ($c.Count -gt 1) { $rest = $c[1..($c.Count-1)] }
    $ok = & $exe @rest -c "import sys; print(int((3,10) <= sys.version_info[:2] <= (3,13)))" 2>$null
    if ($LASTEXITCODE -eq 0 -and $ok -eq "1") { $base = @{ exe = $exe; rest = $rest }; break }
  } catch { }
}
if (-not $base) { throw "No se encontró Python 3.10-3.13. Instalar desde python.org (con el lanzador 'py')." }
Write-Host ">> Python: $(& $base.exe @($base.rest) -V)"

if (-not (Test-Path $Venv)) {
  Write-Host ">> Creando $Venv"
  Run $base.exe (@($base.rest) + @("-m","venv",$Venv))
}
$Py = Join-Path $Venv "Scripts\python.exe"
Run $Py @("-m","pip","install","--upgrade","pip","wheel")

if ($TorchIndex -eq "pypi") {
  Write-Host ">> Instalando torch desde PyPI"
  Run $Py @("-m","pip","install","torch")
} else {
  Write-Host ">> Instalando torch desde https://download.pytorch.org/whl/$TorchIndex"
  Run $Py @("-m","pip","install","torch","--index-url","https://download.pytorch.org/whl/$TorchIndex")
}

Write-Host ">> Instalando dependencias"
Run $Py @("-m","pip","install","-r","requirements-dev.txt")
Run $Py @("-m","pip","install","-e",".","--no-deps")

& $Py -m pip freeze --exclude-editable | Out-File -Encoding ascii requirements.lock

if (-not (Test-Path ".env")) { Copy-Item ".env.example" ".env"; Write-Host ">> Creado .env (completar TABPFN_TOKEN)" }
if (Test-Path ".git") { & (Join-Path $Venv "Scripts\pre-commit.exe") install }

& $Py scripts\check_env.py

Write-Host ""
Write-Host ">> Listo. Activar con:  .\$Venv\Scripts\Activate.ps1"
