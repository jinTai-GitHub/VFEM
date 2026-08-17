# run_IErange_sweep.ps1
# 扫描 AEM_IEArea 积分区域参数, 研究其对二次场计算精度的影响:
#   从 ±$startV 开始, 每次增大 $stepV, 直到 ±$endV
#   每组参数: 修改 VFEM_survey.json -> 删除 VFEM_mumps 缓存 -> mpiexec 跑正演
#   正演结果由程序自动增量追加到 survey 指定的 obsData csv 中
#
# 用法(PowerShell):
#   cd D:\Documents\PhDMine\codes\VFEM\tests
#   powershell -ExecutionPolicy Bypass -File .\run_IErange_sweep.ps1

$ErrorActionPreference = "Stop"

# ===== 扫描参数 =====
$startV = 100     # 起始值
$endV   = 1000    # 结束值
$stepV  = 50      # 步长
$nProc  = 14      # mpi 进程数

# ===== 路径 =====
$testDir    = "D:\Documents\PhDMine\codes\VFEM\tests"   # 程序运行目录(exe所在, json内为相对路径)
$exeName    = ".\phdThesis_ch4_01.exe"
$mainJson   = "D:\Documents\PhDMine\codes\VFEM\tests\workspace\phd_ch4_01\main.json"
$surveyJson = "D:\Documents\PhDMine\codes\VFEM\tests\workspace\phd_ch4_01\VFEM_survey.json"
$mumpsDir   = "D:\Documents\PhDMine\codes\VFEM\tests\workspace\phd_ch4_01\VFEM_mumps"

$sweepStart = Get-Date

for ($v = $startV; $v -le $endV; $v += $stepV) {
    $newData = "-$v,$v,-$v,$v,-$v,$v"
    Write-Host ""
    Write-Host "========== $(Get-Date -Format 'HH:mm:ss')  IE range: $newData =========="

    # 1. 修改 VFEM_survey.json 中 AEM_IEArea 的 data 数值(只替换数字部分, 保持文件原格式)
    $content = [System.IO.File]::ReadAllText($surveyJson)
    $regex   = [regex]'(?s)("AEM_IEArea"\s*:\s*\{.*?"data"\s*:\s*\[\s*)[^\]]*?(\s*\])'
    if (-not $regex.IsMatch($content)) { throw "在 $surveyJson 中未找到 AEM_IEArea 的 data 字段" }
    $content = $regex.Replace($content, "`${1}$newData`${2}", 1)
    [System.IO.File]::WriteAllText($surveyJson, $content, (New-Object System.Text.UTF8Encoding($false)))
    Write-Host "已更新 VFEM_survey.json: AEM_IEArea = [$newData]"

    # 2. 强制删除 mumps 缓存
    if (Test-Path $mumpsDir) {
        Remove-Item $mumpsDir -Recurse -Force
        Write-Host "已删除 $mumpsDir"
    }

    # 3. 运行正演
    Push-Location $testDir
    try {
        mpiexec -n $nProc $exeName -json $mainJson
        if ($LASTEXITCODE -ne 0) {
            Write-Warning "IE=$v 运行退出码非零: $LASTEXITCODE, 继续下一组参数"
        }
    } finally {
        Pop-Location
    }
    Write-Host "---------- IE=$v 完成, 耗时 $([int]((Get-Date) - $sweepStart).TotalMinutes) min(累计) ----------"
}

Write-Host ""
Write-Host "全部参数扫描完成, 总耗时 $((Get-Date) - $sweepStart)"
