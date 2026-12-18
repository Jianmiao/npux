# B3 剩余重段串行链（136x240），新代码
$root = 'E:\Intel NPU推理后端自建'
Set-Location $root
$env:PYTHONPATH = $root
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:NPUX_TIME = '1'
$segs = @(
  'in8_tr:16000',
  'mid:18000',
  'out0:17000',
  'out1:17000',
  'out2:17000',
  'in7_tr:16000',
  'out3:14000',
  'out4:14000',
  'out5:14000'
)
$log = Join-Path $root 'artifacts\layout\b136_chain.log'
foreach ($s in $segs) {
  $parts = $s -split ':'
  $name = $parts[0]; $lim = $parts[1]
  $map = Join-Path $root "artifacts\layout\${name}_segmap_136x240.json"
  if (Test-Path $map) { Add-Content -Path $log -Value "$(Get-Date -Format HH:mm:ss) skip $name (exists)"; continue }
  $env:NPUX_RSS_MB = $lim
  Add-Content -Path $log -Value "$(Get-Date -Format HH:mm:ss) start $name limit=$lim"
  & "$root\.venv\Scripts\python.exe" -u "$root\bench\learn_seg.py" --seg $name --h 136 --w 240 *> "$root\artifacts\layout\b136_$name.log"
  $code = $LASTEXITCODE
  $vcode = 1
  if (Test-Path $map) {
    & "$root\.venv\Scripts\python.exe" "$root\bench\verify_segmap.py" --seg $name --h 136 --w 240 *> "$root\artifacts\layout\b136_${name}_verify.log"
    $vcode = $LASTEXITCODE
  }
  if ((Test-Path $map) -and $vcode -eq 0) {
    Add-Content -Path $log -Value "$(Get-Date -Format HH:mm:ss) PASS $name verify=0"
  } else {
    Add-Content -Path $log -Value "$(Get-Date -Format HH:mm:ss) FAIL $name exit=$code verify=$vcode"
  }
}
Add-Content -Path $log -Value "$(Get-Date -Format HH:mm:ss) chain done"