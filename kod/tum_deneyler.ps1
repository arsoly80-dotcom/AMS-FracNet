# Tüm konfigürasyonları sırayla eğitir, sonra değerlendirir.
# En önemli olanlar önce: A0 (temel) ve A5 (tam AMS-FracNet). Bitmeyenler sonraki gece devam ettirilebilir.
# Kullanım (kod klasöründe):  powershell -ExecutionPolicy Bypass -File tum_deneyler.ps1
#   sadece bazıları:          powershell -ExecutionPolicy Bypass -File tum_deneyler.ps1 A0 A5

$py = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
Set-Location $PSScriptRoot
$liste = if ($args.Count -gt 0) { $args } else { @("A0", "A5", "A1", "A2", "A3", "A4", "A6", "A7") }
$modelKlasoru = Join-Path $PSScriptRoot "..\model"
foreach ($k in $liste) {
    $log = Join-Path $modelKlasoru "$k`_log.csv"
    $agirlik = Join-Path $modelKlasoru "$k`_en_iyi.pt"
    if ((Test-Path $agirlik) -and (Test-Path $log) -and ((Get-Content $log | Measure-Object -Line).Lines -ge 51)) {
        Write-Host "$k zaten tamamlanmış, atlanıyor."
        continue
    }
    Write-Host "===== $k eğitimi başlıyor: $(Get-Date -Format 'HH:mm') ====="
    & $py egit.py --konfig $k
}
Write-Host "===== Değerlendirme: $(Get-Date -Format 'HH:mm') ====="
& $py degerlendir.py
Write-Host "===== Hepsi bitti: $(Get-Date -Format 'HH:mm') ====="
