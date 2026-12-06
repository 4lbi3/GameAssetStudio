$ErrorActionPreference = "Stop"
$RootDir = Split-Path -Parent $PSScriptRoot
$ModelsDir = (Resolve-Path (Join-Path $RootDir "models")).Path -replace '\\', '/'
$VolumeName = "game_asset_studio_models"

Write-Host "Ensuring Docker volume '$VolumeName' exists..."
docker volume create $VolumeName | Out-Null
if ($LASTEXITCODE -ne 0) { throw "Failed to create volume $VolumeName" }

Write-Host "Syncing models from $ModelsDir -> Docker ext4 volume '$VolumeName'..."
docker run --rm -v "${ModelsDir}:/src:ro" -v "${VolumeName}:/dst" alpine sh -c "cp -au /src/. /dst/ && rm -f /dst/diffusion_models/*.part"
if ($LASTEXITCODE -ne 0) { throw "Model sync into $VolumeName failed with exit code $LASTEXITCODE" }

Write-Host "Model volume sync complete:"
docker run --rm -v "${VolumeName}:/dst:ro" alpine sh -c "ls -lh /dst/diffusion_models /dst/text_encoders /dst/birefnet"
