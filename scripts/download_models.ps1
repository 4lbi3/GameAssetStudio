param(
    [ValidateSet("laptop", "starter", "blackwell", "all", "core", "aa", "flux", "birefnet", "anim", "anim_nvfp4", "fast_q4", "fast_nvfp4", "control")]
    [string]$Target = "laptop",
    [switch]$InDocker,
    [string]$ContainerName = "game-asset-studio"
)

$ErrorActionPreference = "Stop"
$RootDir = Split-Path -Parent $PSScriptRoot
if ($InDocker -and -not $PSBoundParameters.ContainsKey("Target")) { $Target = "starter" }

if ($Target -eq "laptop") {
    if ($InDocker) { throw "The laptop preset uses the native models directory." }
    $python = Join-Path $RootDir ".venv/Scripts/python.exe"
    if (-not (Test-Path $python)) { $python = "python" }
    & $python (Join-Path $PSScriptRoot "download_models.py") --preset laptop
    exit $LASTEXITCODE
}

$Downloads = @(
    # --- Core fast Qwen-Image-Edit-2511 (Apache 2.0) ---
    @{
        Group = "core"
        Name = "Qwen-Image-Edit-2511 Q4_K_M GGUF (Apache 2.0)"
        Url = "https://huggingface.co/unsloth/Qwen-Image-Edit-2511-GGUF/resolve/main/qwen-image-edit-2511-Q4_K_M.gguf"
        Dest = Join-Path $RootDir "models\unet\qwen-image-edit-2511-Q4_K_M.gguf"
        ExpectedBytes = [int64]12842830432
    },
    @{
        Group = "core"
        Name = "Qwen 2.5 VL 7B FP8 Scaled Text Encoder (Apache 2.0)"
        Url = "https://huggingface.co/Comfy-Org/Qwen-Image_ComfyUI/resolve/main/split_files/text_encoders/qwen_2.5_vl_7b_fp8_scaled.safetensors"
        Dest = Join-Path $RootDir "models\text_encoders\qwen_2.5_vl_7b_fp8_scaled.safetensors"
        ExpectedBytes = [int64]9384670680
    },
    @{
        Group = "core"
        Name = "Qwen Image VAE (Apache 2.0)"
        Url = "https://huggingface.co/Comfy-Org/Qwen-Image_ComfyUI/resolve/main/split_files/vae/qwen_image_vae.safetensors"
        Dest = Join-Path $RootDir "models\vae\qwen_image_vae.safetensors"
        ExpectedBytes = [int64]253806246
    },
    @{
        Group = "core"
        Name = "Qwen-Image-Edit-2511 Lightning 4-Steps LoRA (Apache 2.0)"
        Url = "https://huggingface.co/lightx2v/Qwen-Image-Edit-2511-Lightning/resolve/main/Qwen-Image-Edit-2511-Lightning-4steps-V1.0-bf16.safetensors"
        Dest = Join-Path $RootDir "models\loras\Qwen-Image-Edit-2511-Lightning-4steps-V1.0-bf16.safetensors"
        ExpectedBytes = [int64]849608296
    },
    # --- Phase 1 AA Upgrades: Q6_K + 8-Step Lightning + Qwen-Image-2512 (Apache 2.0) ---
    @{
        Group = "aa"
        Name = "Qwen-Image-Edit-2511 Q6_K GGUF (Apache 2.0)"
        Url = "https://huggingface.co/unsloth/Qwen-Image-Edit-2511-GGUF/resolve/main/qwen-image-edit-2511-Q6_K.gguf"
        Dest = Join-Path $RootDir "models\unet\qwen-image-edit-2511-Q6_K.gguf"
        ExpectedBytes = [int64]17947757152
    },
    @{
        Group = "aa"
        Name = "Qwen-Image-Edit-2511 Lightning 8-Steps LoRA (Apache 2.0)"
        Url = "https://huggingface.co/lightx2v/Qwen-Image-Edit-2511-Lightning/resolve/main/Qwen-Image-Edit-2511-Lightning-8steps-V1.0-bf16.safetensors"
        Dest = Join-Path $RootDir "models\loras\Qwen-Image-Edit-2511-Lightning-8steps-V1.0-bf16.safetensors"
        ExpectedBytes = [int64]849608296
    },
    @{
        Group = "aa"
        Name = "Qwen-Image-2512 Q6_K GGUF Text-to-Image (Apache 2.0)"
        Url = "https://huggingface.co/unsloth/Qwen-Image-2512-GGUF/resolve/main/qwen-image-2512-Q6_K.gguf"
        Dest = Join-Path $RootDir "models\unet\qwen-image-2512-Q6_K.gguf"
        ExpectedBytes = [int64]17948936736
    },
    @{
        Group = "aa"
        Name = "Qwen-Image-2512 Lightning 8-Steps LoRA (Apache 2.0)"
        Url = "https://huggingface.co/lightx2v/Qwen-Image-2512-Lightning/resolve/main/Qwen-Image-2512-Lightning-8steps-V1.0-bf16.safetensors"
        Dest = Join-Path $RootDir "models\loras\Qwen-Image-2512-Lightning-8steps-V1.0-bf16.safetensors"
        ExpectedBytes = [int64]849608296
    },
    @{
        Group = "fast_q4"
        Name = "Qwen-Image-2512 Q4_K_M GGUF Text-to-Image (Apache 2.0, 16GB VRAM Resident)"
        Url = "https://huggingface.co/unsloth/Qwen-Image-2512-GGUF/resolve/main/qwen-image-2512-Q4_K_M.gguf"
        Dest = Join-Path $RootDir "models\unet\qwen-image-2512-Q4_K_M.gguf"
        ExpectedBytes = [int64]13299575328
    },
    @{
        Group = "fast_nvfp4"
        Name = "Qwen-Image-2512 NVFP4 Blackwell Native (Apache 2.0, 10.84 GiB VRAM Resident)"
        Url = "https://huggingface.co/Hippotes/Qwen-Image-2512-quants/resolve/main/qwen-image-2512-nvfp4.safetensors"
        Dest = Join-Path $RootDir "models\diffusion_models\qwen-image-2512-nvfp4.safetensors"
        ExpectedBytes = [int64]11640471482
    },
    @{
        Group = "fast_nvfp4"
        Name = "Qwen-Image-Edit-2511 NVFP4 Blackwell Native (Apache 2.0, 10.84 GiB VRAM Resident)"
        Url = "https://huggingface.co/naxneri/Qwen_image_edit_2511_nvfp4/resolve/main/qwen_image_edit_2511_nvfp4.safetensors"
        Dest = Join-Path $RootDir "models\diffusion_models\qwen_image_edit_2511_nvfp4.safetensors"
        ExpectedBytes = [int64]11640471562
    },
    # --- Universal MIT Background Cutout ---
    @{
        Group = "birefnet"
        Name = "BiRefNet General Epoch 244 ONNX (MIT License)"
        Url = "https://github.com/danielgatis/rembg/releases/download/v0.0.0/BiRefNet-general-epoch_244.onnx"
        Dest = Join-Path $RootDir "models\birefnet\BiRefNet-general-epoch_244.onnx"
        ExpectedBytes = [int64]972666916
    },
    # --- Fast FLUX.2 [klein] 4B (Apache 2.0) ---
    @{
        Group = "flux"
        Name = "FLUX.2 [klein] 4B Diffusion Model (Apache 2.0)"
        Url = "https://huggingface.co/black-forest-labs/FLUX.2-klein-4B/resolve/main/flux-2-klein-4b.safetensors"
        Dest = Join-Path $RootDir "models\diffusion_models\flux-2-klein-4b.safetensors"
        ExpectedBytes = [int64]7751105712
    },
    @{
        Group = "flux"
        Name = "Qwen 3 4B Text Encoder for FLUX.2 Klein (Apache 2.0)"
        Url = "https://huggingface.co/Comfy-Org/z_image_turbo/resolve/main/split_files/text_encoders/qwen_3_4b.safetensors"
        Dest = Join-Path $RootDir "models\text_encoders\qwen_3_4b.safetensors"
        ExpectedBytes = [int64]8044982048
    },
    @{
        Group = "flux"
        Name = "FLUX.2 VAE (flux2-dev repack, license unverified)"
        Url = "https://huggingface.co/Comfy-Org/flux2-dev/resolve/main/split_files/vae/flux2-vae.safetensors"
        Dest = Join-Path $RootDir "models\vae\flux2-vae.safetensors"
        ExpectedBytes = [int64]336213556
    },
    # --- Phase 2 Animation: Wan 2.2 I2V / FLF2V 14B FP8 + 4-Step Lightning (Apache 2.0) ---
    @{
        Group = "anim"
        Name = "Wan 2.2 I2V/FLF2V 14B High-Noise FP8 Scaled (Apache 2.0)"
        Url = "https://huggingface.co/Comfy-Org/Wan_2.2_ComfyUI_Repackaged/resolve/main/split_files/diffusion_models/wan2.2_i2v_high_noise_14B_fp8_scaled.safetensors"
        Dest = Join-Path $RootDir "models\diffusion_models\wan2.2_i2v_high_noise_14B_fp8_scaled.safetensors"
        ExpectedBytes = [int64]14294742832
    },
    @{
        Group = "anim"
        Name = "Wan 2.2 I2V/FLF2V 14B Low-Noise FP8 Scaled (Apache 2.0)"
        Url = "https://huggingface.co/Comfy-Org/Wan_2.2_ComfyUI_Repackaged/resolve/main/split_files/diffusion_models/wan2.2_i2v_low_noise_14B_fp8_scaled.safetensors"
        Dest = Join-Path $RootDir "models\diffusion_models\wan2.2_i2v_low_noise_14B_fp8_scaled.safetensors"
        ExpectedBytes = [int64]14294742832
    },
    @{
        Group = "anim"
        Name = "Wan 2.2 I2V LightX2V 4-Steps LoRA High-Noise (Apache 2.0)"
        Url = "https://huggingface.co/Comfy-Org/Wan_2.2_ComfyUI_Repackaged/resolve/main/split_files/loras/wan2.2_i2v_lightx2v_4steps_lora_v1_high_noise.safetensors"
        Dest = Join-Path $RootDir "models\loras\wan2.2_i2v_lightx2v_4steps_lora_v1_high_noise.safetensors"
        ExpectedBytes = [int64]1226977424
    },
    @{
        Group = "anim"
        Name = "Wan 2.2 I2V LightX2V 4-Steps LoRA Low-Noise (Apache 2.0)"
        Url = "https://huggingface.co/Comfy-Org/Wan_2.2_ComfyUI_Repackaged/resolve/main/split_files/loras/wan2.2_i2v_lightx2v_4steps_lora_v1_low_noise.safetensors"
        Dest = Join-Path $RootDir "models\loras\wan2.2_i2v_lightx2v_4steps_lora_v1_low_noise.safetensors"
        ExpectedBytes = [int64]1226977424
    },
    @{
        Group = "anim"
        Name = "Wan UMT5-XXL FP8 Scaled Text Encoder (Apache 2.0)"
        Url = "https://huggingface.co/Comfy-Org/Wan_2.1_ComfyUI_repackaged/resolve/main/split_files/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors"
        Dest = Join-Path $RootDir "models\text_encoders\umt5_xxl_fp8_e4m3fn_scaled.safetensors"
        ExpectedBytes = [int64]6735906897
    },
    @{
        Group = "anim"
        Name = "Wan 2.1 Video VAE (Apache 2.0)"
        Url = "https://huggingface.co/Comfy-Org/Wan_2.2_ComfyUI_Repackaged/resolve/main/split_files/vae/wan_2.1_vae.safetensors"
        Dest = Join-Path $RootDir "models\vae\wan_2.1_vae.safetensors"
        ExpectedBytes = [int64]253815318
    },
    # --- Optional Blackwell Native Wan 2.2 I2V 14B NVFP4 Mixed (~9.8 GiB/phase, stays VRAM-resident on 16GB) ---
    @{
        Group = "anim_nvfp4"
        Name = "Wan 2.2 I2V 14B High-Noise NVFP4 Mixed"
        Url = "https://huggingface.co/GitMylo/Wan_2.2_nvfp4/resolve/main/wan2.2_i2v_high_noise_14B_nvfp4_mixed.safetensors"
        Dest = Join-Path $RootDir "models\diffusion_models\wan2.2_i2v_high_noise_14B_nvfp4_mixed.safetensors"
        ExpectedBytes = [int64]10535921496
    },
    @{
        Group = "anim_nvfp4"
        Name = "Wan 2.2 I2V 14B Low-Noise NVFP4 Mixed"
        Url = "https://huggingface.co/GitMylo/Wan_2.2_nvfp4/resolve/main/wan2.2_i2v_low_noise_14B_nvfp4_mixed.safetensors"
        Dest = Join-Path $RootDir "models\diffusion_models\wan2.2_i2v_low_noise_14B_nvfp4_mixed.safetensors"
        ExpectedBytes = [int64]10535921496
    },
    # --- Optional Slice 48 Spatial Pose & Video Motion Control (Apache 2.0) ---
    @{
        Group = "control"
        Name = "Qwen-Image Depth DiffSynth ControlNet Patch (Apache 2.0, 2.11 GiB)"
        Url = "https://huggingface.co/Comfy-Org/Qwen-Image-DiffSynth-ControlNets/resolve/main/split_files/model_patches/qwen_image_depth_diffsynth_controlnet.safetensors"
        Dest = Join-Path $RootDir "models\model_patches\qwen_image_depth_diffsynth_controlnet.safetensors"
        ExpectedBytes = [int64]2266838080
    },
    @{
        Group = "control"
        Name = "Wan 2.2 Fun Control 14B High-Noise FP8 Scaled (Apache 2.0, 13.31 GiB)"
        Url = "https://huggingface.co/Comfy-Org/Wan_2.2_ComfyUI_Repackaged/resolve/main/split_files/diffusion_models/wan2.2_fun_control_high_noise_14B_fp8_scaled.safetensors"
        Dest = Join-Path $RootDir "models\diffusion_models\wan2.2_fun_control_high_noise_14B_fp8_scaled.safetensors"
        ExpectedBytes = [int64]14296064656
    },
    @{
        Group = "control"
        Name = "Wan 2.2 Fun Control 14B Low-Noise FP8 Scaled (Apache 2.0, 13.31 GiB)"
        Url = "https://huggingface.co/Comfy-Org/Wan_2.2_ComfyUI_Repackaged/resolve/main/split_files/diffusion_models/wan2.2_fun_control_low_noise_14B_fp8_scaled.safetensors"
        Dest = Join-Path $RootDir "models\diffusion_models\wan2.2_fun_control_low_noise_14B_fp8_scaled.safetensors"
        ExpectedBytes = [int64]14296064656
    }
)

$Workflows = @(
    @{
        Name = "Official ComfyUI Qwen-Image-Edit-2511 Workflow Template"
        Url = "https://raw.githubusercontent.com/Comfy-Org/workflow_templates/refs/heads/main/templates/image_qwen_image_edit_2511.json"
        Dest = Join-Path $RootDir "workflows\image_qwen_image_edit_2511.json"
    },
    @{
        Name = "Official ComfyUI Qwen-Image Concept Generation Workflow Template"
        Url = "https://raw.githubusercontent.com/Comfy-Org/workflow_templates/refs/heads/main/templates/image_qwen_image.json"
        Dest = Join-Path $RootDir "workflows\image_qwen_image.json"
    },
    @{
        Name = "Official ComfyUI FLUX.2-klein-4B Image Edit Workflow Template"
        Url = "https://raw.githubusercontent.com/Comfy-Org/workflow_templates/refs/heads/main/templates/image_flux2_klein_image_edit_4b_distilled.json"
        Dest = Join-Path $RootDir "workflows\image_flux2_klein_image_edit_4b_distilled.json"
    },
    @{
        Name = "Official ComfyUI Wan 2.2 14B First-Last Frame Video Workflow Template"
        Url = "https://raw.githubusercontent.com/Comfy-Org/workflow_templates/refs/heads/main/templates/video_wan2_2_14B_flf2v.json"
        Dest = Join-Path $RootDir "workflows\video_wan2_2_14B_flf2v.json"
    }
)

foreach ($wf in $Workflows) {
    $parent = Split-Path -Parent $wf.Dest
    New-Item -ItemType Directory -Path $parent -Force | Out-Null
    Write-Host "Downloading $($wf.Name)..."
    & curl.exe -sSL --fail --retry 3 -o $wf.Dest $wf.Url
    if ($LASTEXITCODE -ne 0) {
        throw "Failed to download workflow template: $($wf.Url)"
    }
}

foreach ($item in $Downloads) {
    $leafName = Split-Path -Leaf $item.Dest
    if ($Target -eq "starter") {
        $inStarter = ($item.Group -in @("core", "fast_q4", "birefnet")) -or ($leafName -in @(
            "Qwen-Image-Edit-2511-Lightning-8steps-V1.0-bf16.safetensors",
            "Qwen-Image-2512-Lightning-8steps-V1.0-bf16.safetensors"
        ))
        if (-not $inStarter) { continue }
    } elseif ($Target -eq "blackwell") {
        $inBlackwell = ($item.Group -in @("fast_nvfp4", "birefnet")) -or ($leafName -in @(
            "qwen_2.5_vl_7b_fp8_scaled.safetensors",
            "qwen_image_vae.safetensors",
            "Qwen-Image-Edit-2511-Lightning-4steps-V1.0-bf16.safetensors",
            "Qwen-Image-Edit-2511-Lightning-8steps-V1.0-bf16.safetensors",
            "Qwen-Image-2512-Lightning-8steps-V1.0-bf16.safetensors"
        ))
        if (-not $inBlackwell) { continue }
    } elseif ($Target -eq "all" -and $item.Group -eq "control") {
        continue
    } elseif ($Target -ne "all" -and $item.Group -ne $Target) {
        continue
    }

    $dest = $item.Dest
    $expected = $item.ExpectedBytes
    $leaf = Split-Path -Leaf $dest

    if ($InDocker) {
        $relFromModels = $dest.Substring((Join-Path $RootDir "models").Length).TrimStart('\', '/').Replace('\', '/')
        $dockerDest = "/workspace/ComfyUI/models/$relFromModels"
        $dockerParent = ($dockerDest -replace '/[^/]+$', '')
        & docker exec $ContainerName mkdir -p $dockerParent | Out-Null
        $existingStr = (& docker exec $ContainerName sh -c "stat -c %s '$dockerDest' 2>/dev/null || echo -1").Trim()
        $existingLen = [int64]$existingStr
        if ($existingLen -ge 0) {
            if ($expected -le 0 -and $existingLen -gt 1048576) {
                Write-Host "[OK] Already present in Docker: $leaf ($existingLen bytes)"
                continue
            } elseif ($expected -gt 0 -and $existingLen -eq $expected) {
                Write-Host "[OK] Already complete in Docker: $leaf ($existingLen bytes)"
                continue
            } elseif ($expected -gt 0 -and $existingLen -gt $expected) {
                Write-Warning "Docker file $leaf larger than expected ($existingLen > $expected); removing and redownloading."
                & docker exec $ContainerName rm -f $dockerDest | Out-Null
            } else {
                Write-Host "[RESUME] Partial Docker file found ($([math]::Round($existingLen/1MB,1)) MB): $leaf"
            }
        } else {
            Write-Host "[DOWNLOAD -> Docker] $($item.Name)..."
        }

        & docker exec $ContainerName curl -L -C - --fail --retry 3 --retry-delay 5 -sS -o $dockerDest $item.Url
        if ($LASTEXITCODE -ne 0) {
            throw "Docker download failed for $($item.Name) ($($item.Url))"
        }
        $actualLen = [int64]((& docker exec $ContainerName stat -c %s $dockerDest).Trim())
        if ($expected -gt 0 -and $actualLen -ne $expected) {
            throw "Docker size mismatch for ${dockerDest}: got $actualLen bytes, expected $expected bytes"
        }
        Write-Host "[VERIFIED in Docker] $leaf ($actualLen bytes)"
        continue
    }

    $parent = Split-Path -Parent $dest
    New-Item -ItemType Directory -Path $parent -Force | Out-Null

    if (Test-Path -LiteralPath $dest) {
        $existingLen = (Get-Item -LiteralPath $dest).Length
        if ($expected -le 0 -and $existingLen -gt 1048576) {
            Write-Host "[OK] Already present: $(Split-Path -Leaf $dest) ($existingLen bytes)"
            continue
        } elseif ($expected -gt 0 -and $existingLen -eq $expected) {
            Write-Host "[OK] Already complete: $(Split-Path -Leaf $dest) ($existingLen bytes)"
            continue
        } elseif ($expected -gt 0 -and $existingLen -gt $expected) {
            Write-Warning "Existing file $(Split-Path -Leaf $dest) is larger than expected ($existingLen > $expected); removing and redownloading."
            Remove-Item -LiteralPath $dest -Force
        } else {
            Write-Host "[RESUME] Partial file found ($([math]::Round($existingLen/1MB,1)) MB): $(Split-Path -Leaf $dest)"
        }
    } else {
        Write-Host "[DOWNLOAD] $($item.Name)..."
    }

    & curl.exe -L -C - --fail --retry 3 --retry-delay 5 --progress-bar -o $dest $item.Url
    if ($LASTEXITCODE -ne 0) {
        throw "Download failed for $($item.Name) ($($item.Url))"
    }

    $actualLen = (Get-Item -LiteralPath $dest).Length
    if ($expected -gt 0 -and $actualLen -ne $expected) {
        throw "Size mismatch for $($item.Dest): got $actualLen bytes, expected $expected bytes"
    }
    Write-Host "[VERIFIED] $(Split-Path -Leaf $dest) ($actualLen bytes)"
}

Write-Host ""
Write-Host "All requested downloads verified successfully!"
