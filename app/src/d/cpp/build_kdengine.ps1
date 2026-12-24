# Clean-room build script for Kroma-D native engine (libkdengine.so, SDK 0%)
param(
    [string]$Ndk = "C:\Android\sdk\ndk\28.2.13676358"
)
$ErrorActionPreference = "Stop"
$CC = Join-Path $Ndk "toolchains\llvm\prebuilt\windows-x86_64\bin\clang.exe"
$SrcDir = $PSScriptRoot
$OutDir = Join-Path $SrcDir "..\jniLibs\arm64-v8a"
New-Item -ItemType Directory -Force -Path $OutDir | Out-Null
$OutSo = Join-Path $OutDir "libkdengine.so"

& $CC --target=aarch64-none-linux-android31 -O3 -shared -fPIC -Wall -Wextra `
    -I"$SrcDir" `
    (Join-Path $SrcDir "kd_engine.c") `
    -llog -ldl -lm -landroid -o "$OutSo"
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
Write-Host "Built $OutSo ($((Get-Item $OutSo).Length) bytes)"
