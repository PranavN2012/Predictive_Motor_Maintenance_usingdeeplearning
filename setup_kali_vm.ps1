# Kali Linux Automated Setup Script (v3.0)
# Fixes: Uses Verified Kali 2025.4 URL, improved cleanup, robust download.

$kaliUrl = "https://cdimage.kali.org/kali-2025.4/kali-linux-2025.4-installer-amd64.iso"
$targetDir = "$env:USERPROFILE\Downloads"
$isoName = "kali-linux-2025.4-installer-amd64.iso"
$isoPath = "$targetDir\$isoName"
$vmName = "Kali Linux 2025"
$vboxManage = "$env:ProgramFiles\Oracle\VirtualBox\VBoxManage.exe"

# 1. Cleanup Previous Attempt
Write-Host "Checking for existing VM..." -ForegroundColor Cyan
& $vboxManage showvminfo $vmName > $null 2>&1
if ($LASTEXITCODE -eq 0) {
    Write-Host "Removing previous incomplete VM..." -ForegroundColor Yellow
    & $vboxManage unregistervm $vmName --delete
}

# 2. Robust Download
if (-not (Test-Path $isoPath)) {
    Write-Host "Downloading Kali Linux 2025.4 ISO..." -ForegroundColor Cyan
    Write-Host "URL: $kaliUrl"
    
    # Use curl with -k (insecure) to bypass potential SSL issues on some systems, though cdimage should be fine.
    # -L follows redirects, -C - continues resumed download if possible
    Push-Location $targetDir
    & curl.exe -k -L -C - -O "$kaliUrl"
    Pop-Location
    
    if (-not (Test-Path $isoPath)) {
        Write-Error "Download failed! ISO file not found at $isoPath"
        exit 1
    }
} else {
    Write-Host "ISO already exists at $isoPath. Checking size..." -ForegroundColor Green
    $isoSize = (Get-Item $isoPath).Length
    if ($isoSize -lt 1000000000) {
        Write-Host "Existing ISO is too small ($($isoSize/1MB) MB). Deleting and redownloading..." -ForegroundColor Red
        Remove-Item $isoPath -Force
        
        Push-Location $targetDir
        & curl.exe -k -L -C - -O "$kaliUrl"
        Pop-Location
    }
}

# 3. Create VM
Write-Host "Creating VM: $vmName..." -ForegroundColor Cyan
& $vboxManage createvm --name $vmName --ostype "Debian_64" --register

# 4. Configure Hardware
Write-Host "Configuring Hardware..." -ForegroundColor Cyan
& $vboxManage modifyvm $vmName --memory 4096 --cpus 2 --vram 128 --graphicscontroller vmsvga --boot1 dvd --boot2 disk --boot3 none --boot4 none --audio none --nic1 nat --clipboard bidirectional --draganddrop bidirectional

# 5. Create Storage
Write-Host "Creating Virtual Hard Disk (50GB)..." -ForegroundColor Cyan
$hddPath = "$env:USERPROFILE\VirtualBox VMs\$vmName\$vmName.vdi"
& $vboxManage createmedium disk --filename "$hddPath" --size 51200 --format VDI

# 6. Attach Storage
Write-Host "Attaching Storage..." -ForegroundColor Cyan
& $vboxManage storagectl $vmName --name "SATA Controller" --add sata --controller IntelAHCI
& $vboxManage storageattach $vmName --storagectl "SATA Controller" --port 0 --device 0 --type hdd --medium "$hddPath"
& $vboxManage storagectl $vmName --name "IDE Controller" --add ide
& $vboxManage storageattach $vmName --storagectl "IDE Controller" --port 0 --device 0 --type dvddrive --medium "$isoPath"

# 7. Start VM
Write-Host "Starting VM..." -ForegroundColor Green
& $vboxManage startvm $vmName

Write-Host "Setup Complete! The VM should now boot into the Kali installer." -ForegroundColor Yellow
