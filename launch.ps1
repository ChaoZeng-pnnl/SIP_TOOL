$project = Split-Path -Parent $MyInvocation.MyCommand.Path
$python = Join-Path $project '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $python)) {
    Write-Error 'Project Python environment not found. Install requirements.txt or open the packaged SIPNNL.exe.'
    exit 1
}
& $python (Join-Path $project 'run.py') @args
