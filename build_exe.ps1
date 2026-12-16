$project = Split-Path -Parent $MyInvocation.MyCommand.Path
$python = Join-Path $project '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $python)) {
    Write-Error 'Create .venv and install requirements-build.txt before building.'
    exit 1
}
Push-Location $project
try {
    & $python -m unittest discover -s tests -p 'test_*.py'
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    & $python -m PyInstaller --noconfirm --distpath dist_studio --workpath build_dir 'SIPy Next.spec'
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    $release = Join-Path $project 'dist_studio\SIPNNL'
    Copy-Item -LiteralPath (Join-Path $project 'QUICKSTART.txt') -Destination $release -Force
    Copy-Item -LiteralPath (Join-Path $project 'README.md') -Destination $release -Force
    Copy-Item -LiteralPath (Join-Path $project 'examples') -Destination $release -Recurse -Force
    exit 0
} finally {
    Pop-Location
}
