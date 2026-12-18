# 等 in8_res（pid 712 worker / 33296 wrapper）结束后：修 in4_tr → 跑剩余 9 段串行链
$root = 'E:\Intel NPU推理后端自建'
$log = Join-Path $root 'artifacts\layout\b136_launcher.log'
function W($m) { Add-Content -Path $log -Value "$(Get-Date -Format 'MM-dd HH:mm:ss') $m" }
W "launcher up; waiting for in8_res"
while ((Get-Process -Id 712 -ErrorAction SilentlyContinue) -or (Get-Process -Id 33296 -ErrorAction SilentlyContinue)) {
  Start-Sleep -Seconds 30
}
W "in8_res exited"
Set-Location $root
$env:PYTHONPATH = $root
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:NPUX_RSS_MB = '11000'
& "$root\.venv\Scripts\python.exe" "$root\bench\fix_in4_tr.py" *> "$root\artifacts\layout\fix_in4_tr.log"
$c = $LASTEXITCODE
W "fix_in4_tr exit=$c"
if ($c -ne 0) { W "ABORT: fix_in4_tr failed, chain not started"; exit 1 }
Remove-Item Env:NPUX_RSS_MB -ErrorAction SilentlyContinue
& "$root\bench\run_remaining_136.ps1"
W "launcher done"