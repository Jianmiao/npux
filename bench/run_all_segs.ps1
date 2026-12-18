# 逐段批量学习：每段一个独立进程，避免 torch/blob 逐段累积把内存打满。
# 用法：powershell -File bench\run_all_segs.ps1 [-H 135] [-W 240]
param([int]$H = 135, [int]$W = 240)

$ErrorActionPreference = 'Continue'
Set-Location 'E:\Intel NPU推理后端自建'
$env:PYTHONPATH = 'E:\Intel NPU推理后端自建'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:NPUX_RSS_MB = '3500'

$segs = @('conv_in','in1_res','in2_res','in3_down','in4_res','in4_tr','in5_res','in5_tr',
          'in6_down','in7_res','in7_tr','in8_res','in8_tr','mid','out0','out1','out2',
          'out3','out4','out5','out6','out7','out8','out')
foreach ($s in $segs) {
    $log = "artifacts\layout\batch_${s}_${H}x${W}.log"
    if (Test-Path $log) {
        $txt = Get-Content $log -Raw
        if ($txt -match '逐字节一致') { "跳过 $s（已有 0 差异记录）"; continue }
    }
    "[$(Get-Date -Format 'HH:mm:ss')] 开始 $s"
    & '.venv\Scripts\python.exe' 'bench\learn_seg.py' --seg $s --h $H --w $W *> $log
    $tail = (Get-Content $log -Tail 3) -join ' | '
    "[$(Get-Date -Format 'HH:mm:ss')] 结束 $s : $tail"
}
"[$(Get-Date -Format 'HH:mm:ss')] 全部完成"