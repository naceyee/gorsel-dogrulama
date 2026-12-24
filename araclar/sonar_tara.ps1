# Yerel SonarQube taramasi. Yalnizca kaynak kod baglanir; .venv, veri seti ve
# modeller kapsayiciya hic verilmedigi icin tarama hizli biter.
# Once: python -m pytest --cov --cov-report=xml
$ErrorActionPreference = 'Stop'
$kok = Split-Path $PSScriptRoot -Parent
$satir = Get-Content -LiteralPath "$kok\.env" | Where-Object { $_ -like 'SONAR_SIFRE=*' }
$sifre = $satir -replace '^SONAR_SIFRE=', ''
$kimlik = [Convert]::ToBase64String([Text.Encoding]::ASCII.GetBytes("admin:$sifre"))
$baslik = @{ Authorization = "Basic $kimlik" }
$adres = 'http://127.0.0.1:9000'
$ad = "tarama-$(Get-Date -Format yyyyMMddHHmmss)"
$env:SONAR_TOKEN = (Invoke-RestMethod "$adres/api/user_tokens/generate" -Method Post -Headers $baslik -Body @{ name = $ad }).token
try {
    $baglar = foreach ($yol in 'sahtecilik', 'egitim', 'tests', 'uygulama.py', 'coverage.xml', 'sonar-project.properties') {
        '-v'; "$kok\${yol}:/usr/src/${yol}:ro"
    }
    docker run --rm --network container:sonarqube-odev -e SONAR_HOST_URL=http://localhost:9000 -e SONAR_TOKEN @baglar `
        sonarsource/sonar-scanner-cli '-Dsonar.working.directory=/tmp/.scannerwork' '-Dsonar.scm.disabled=true'
    $kod = $LASTEXITCODE
}
finally {
    Invoke-RestMethod "$adres/api/user_tokens/revoke" -Method Post -Headers $baslik -Body @{ name = $ad } | Out-Null
    $env:SONAR_TOKEN = $null
}
exit $kod
