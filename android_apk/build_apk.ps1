$ErrorActionPreference = "Stop"

$Root = Split-Path -Parent $PSScriptRoot
$ApkDir = $PSScriptRoot
$BuildDir = Join-Path $ApkDir "build"
$AssetsWww = Join-Path $BuildDir "assets\www"
$ResDir = Join-Path $ApkDir "res"
$Sdk = "$env:LOCALAPPDATA\Android\Sdk"
$BuildTools = "$Sdk\build-tools\35.0.0"
$PlatformJar = "$Sdk\platforms\android-35\android.jar"
$JdkBin = "C:\Program Files\Microsoft\jdk-21.0.12.101-hotspot\bin"

if (Test-Path $BuildDir) { Remove-Item $BuildDir -Recurse -Force }
New-Item -ItemType Directory -Path "$BuildDir\gen", "$BuildDir\classes", "$BuildDir\dex", "$AssetsWww" -Force | Out-Null

# Copy latest web app into APK assets
Copy-Item "$Root\yakala_app\*" -Destination $AssetsWww -Recurse -Force

# Generate crisp 192x192 PNG launcher icon if missing
$IconOut = "$ResDir\mipmap-xxxhdpi\ic_launcher.png"
if (-not (Test-Path $IconOut)) {
    New-Item -ItemType Directory -Path (Split-Path $IconOut -Parent) -Force | Out-Null
    & "$Root\.venv\Scripts\python.exe" -c @"
import zlib, struct, math
from pathlib import Path
W, H = 192, 192
rows = []
cx, cy = W/2, H/2
for y in range(H):
    row = bytearray([0])
    for x in range(W):
        dx, dy = (x - cx) / 96.0, (y - cy) / 96.0
        r = math.hypot(dx, dy)
        # Dark rounded background with cyan-emerald 3D camera ring
        if max(abs(dx), abs(dy)) > 0.94:
            row.extend([7, 10, 16, 0])
        elif 0.56 <= r <= 0.68:
            t = (dx + dy + 2.0) / 4.0
            row.extend([int(34*(1-t)+16*t), int(211*(1-t)+185*t), int(238*(1-t)+129*t), 255])
        elif 0.24 <= r <= 0.34:
            row.extend([226, 248, 255, 255])
        elif abs(dy) < 0.04 and r < 0.62:
            row.extend([34, 211, 238, 220])
        elif r < 0.14:
            row.extend([16, 185, 129, 255])
        else:
            row.extend([11, 18, 32, 255])
    rows.append(bytes(row))
def chunk(tag, data):
    return struct.pack('>I', len(data)) + tag + data + struct.pack('>I', zlib.crc32(tag + data) & 0xffffffff)
ihdr = struct.pack('>IIBBBBB', W, H, 8, 6, 0, 0, 0)
png = b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', ihdr) + chunk(b'IDAT', zlib.compress(b''.join(rows), 9)) + chunk(b'IEND', b'')
Path(r'$IconOut').write_bytes(png)
print('Icon written:', len(png), 'bytes')
"@
}

Write-Host "[1/6] aapt2 compile..."
& "$BuildTools\aapt2.exe" compile --dir $ResDir -o "$BuildDir\res.zip"
if ($LASTEXITCODE -ne 0) { throw "aapt2 compile failed" }

Write-Host "[2/6] aapt2 link..."
& "$BuildTools\aapt2.exe" link -o "$BuildDir\unsigned.apk" `
    -I $PlatformJar `
    --manifest "$ApkDir\AndroidManifest.xml" `
    --java "$BuildDir\gen" `
    -A "$BuildDir\assets" `
    "$BuildDir\res.zip" `
    --auto-add-overlay
if ($LASTEXITCODE -ne 0) { throw "aapt2 link failed" }

Write-Host "[3/6] javac..."
$JavaFiles = @(Get-ChildItem "$ApkDir\src", "$BuildDir\gen" -Filter "*.java" -Recurse | ForEach-Object { $_.FullName })
& "$JdkBin\javac.exe" --release 11 -cp $PlatformJar -d "$BuildDir\classes" $JavaFiles
if ($LASTEXITCODE -ne 0) { throw "javac failed" }

Write-Host "[4/6] d8..."
$ClassFiles = @(Get-ChildItem "$BuildDir\classes" -Filter "*.class" -Recurse | ForEach-Object { $_.FullName })
& "$BuildTools\d8.bat" --lib $PlatformJar --output "$BuildDir\dex" $ClassFiles
if ($LASTEXITCODE -ne 0) { throw "d8 failed" }

# Add classes.dex to unsigned.apk using Python zipfile
& "$Root\.venv\Scripts\python.exe" -c "import zipfile; z=zipfile.ZipFile(r'$BuildDir\unsigned.apk','a',zipfile.ZIP_DEFLATED); z.write(r'$BuildDir\dex\classes.dex','classes.dex'); z.close()"

Write-Host "[5/6] zipalign..."
& "$BuildTools\zipalign.exe" -f 4 "$BuildDir\unsigned.apk" "$BuildDir\aligned.apk"
if ($LASTEXITCODE -ne 0) { throw "zipalign failed" }

Write-Host "[6/6] apksigner..."
$Keystore = "$ApkDir\debug.keystore"
if (-not (Test-Path $Keystore)) {
    & "$JdkBin\keytool.exe" -genkeypair -v -keystore $Keystore -storepass android -alias androiddebugkey -keypass android -keyalg RSA -keysize 2048 -validity 10000 -dname "CN=Hibrit3DYakala,O=Local,C=TR" | Out-Null
}
$FinalApk = "$ApkDir\Hibrit3DYakala.apk"
& "$BuildTools\apksigner.bat" sign --ks $Keystore --ks-pass pass:android --key-pass pass:android --out $FinalApk "$BuildDir\aligned.apk"
if ($LASTEXITCODE -ne 0) { throw "apksigner failed" }

$Sz = [math]::Round((Get-Item $FinalApk).Length / 1024, 1)
Write-Host "BUILD SUCCESS: $FinalApk ($Sz KB)"
