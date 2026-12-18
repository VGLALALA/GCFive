# Rebuild the Rust trajectory DLL and copy it where the Unreal module picks it up.
$ErrorActionPreference = 'Stop'
Push-Location "$PSScriptRoot\Native"
try {
    cargo build --release --locked
    if ($LASTEXITCODE -ne 0) { throw 'cargo build failed' }
    $out = "$PSScriptRoot\ThirdParty\GolfTrajectory"
    New-Item -ItemType Directory -Force $out | Out-Null
    Copy-Item include\golf_trajectory_ffi.h, target\release\golf_trajectory_ffi.dll, target\release\golf_trajectory_ffi.dll.lib $out
} finally { Pop-Location }
