param([string]$DataRoot = (Join-Path $PSScriptRoot '../public-data'))
$ErrorActionPreference = 'Stop'
$destination = [IO.Path]::GetFullPath($DataRoot)
New-Item -ItemType Directory -Force (Join-Path $destination 'downloads') | Out-Null
$files = @(
    @{Name='pmdata.zip'; Url='https://datasets.simula.no/downloads/pmdata.zip'; Bytes=1416129266},
    @{Name='rais_anonymized.zip'; Url='https://zenodo.org/api/records/7229547/files/rais_anonymized.zip/content'; Bytes=615037493}
)
foreach ($item in $files) {
    $target = Join-Path $destination ('downloads/' + $item.Name)
    if ((Test-Path -LiteralPath $target) -and (Get-Item -LiteralPath $target).Length -eq $item.Bytes) {
        Write-Output ($item.Name + ' already downloaded; preparation verifies hashes/CRC.')
        continue
    }
    & curl.exe -L --fail --retry 3 --connect-timeout 30 -C - --output $target $item.Url
    if ($LASTEXITCODE -ne 0) { throw ('Download failed: ' + $item.Name) }
    if ((Get-Item -LiteralPath $target).Length -ne $item.Bytes) { throw ('Unexpected archive size: ' + $item.Name) }
}
Write-Output 'Downloads complete. Run ops/prepare-public-data.py with public-data-requirements.txt installed.'
