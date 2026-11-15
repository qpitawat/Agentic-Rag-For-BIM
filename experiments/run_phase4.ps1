# เฟส 4 งานรายงาน 2: เปิด evaluator_multi.py แบบ detached (Start-Process) ตาม docs/README.md
#
#   .\experiments\run_phase4.ps1 -Mode pool -Run 1        # 6 วิธี ขนาน 6 process, k=50
#   .\experiments\run_phase4.ps1 -Mode k25                # Vector k=25 รอบเดียว
#   .\experiments\run_phase4.ps1 -Mode latency            # latency42: 1 process ทีละวิธีทีละข้อ ห้ามรันพร้อมรอบอื่น
#
# ชื่อรอบ: r2_p4_<ชุด>_<วิธี|all>_run<n>_<YYYYMMDD> · log: Results/report2/logs/<ชื่อรอบ>.log/.err.log
param(
    [ValidateSet("pool", "k25", "latency")] [string]$Mode,
    [int]$Run = 1,
    [string]$Date = (Get-Date -Format "yyyyMMdd")
)
$ErrorActionPreference = "Stop"
$src = Split-Path -Parent $PSScriptRoot
Set-Location $src
$py = Join-Path $src ".venv\Scripts\python.exe"
$logs = Join-Path $src "Results\report2\logs"
New-Item -ItemType Directory -Force $logs | Out-Null
$env:PYTHONIOENCODING = "utf-8"
$pool = "Data/QuestionSets/qset_pool231_s2026/questions.json"
$lat = "Data/QuestionSets/qset_latency42_from_pool231_s2026/questions.json"
$all = "vector,graph,hybrid,route_fallback,route_llm,route_keyword"

function Launch($name, $questions, $strategies, $k) {
    $args_ = @("-u", "evaluator_multi.py", "--questions", $questions, "--name", $name, "--strategies", $strategies, "--top-k", "$k")
    $p = Start-Process -FilePath $py -ArgumentList $args_ -WorkingDirectory $src -WindowStyle Hidden -PassThru `
        -RedirectStandardOutput (Join-Path $logs "$name.log") -RedirectStandardError (Join-Path $logs "$name.err.log")
    "{0}`t{1}`t{2}" -f (Get-Date -Format s), $p.Id, $name | Add-Content (Join-Path $logs "launched.tsv")
    Write-Output "started $name pid=$($p.Id)"
}

switch ($Mode) {
    "pool" {
        foreach ($s in $all.Split(",")) {
            Launch "r2_p4_pool231_${s}_run${Run}_$Date" $pool $s 50
        }
    }
    "k25" { Launch "r2_p45_pool231_vector_k25_run1_$Date" $pool "vector" 25 }
    "latency" { Launch "r2_p4_latency42_all_run1_$Date" $lat $all 50 }
}
