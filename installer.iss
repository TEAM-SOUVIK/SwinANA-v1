[Setup]
AppName=SwinANA
AppVersion=1.0
DefaultDirName={autopf}\SwinANA
DefaultGroupName=SwinANA
OutputDir=Installer_Output
OutputBaseFilename=SwinANA_Setup_v1.0
Compression=lzma
SolidCompression=yes

[Files]
Source: "dist\main\*"; DestDir: "{app}"; Flags: recursesubdirs

[Icons]
Name: "{group}\SwinANA"; Filename: "{app}\main.exe"
Name: "{commondesktop}\SwinANA"; Filename: "{app}\main.exe"

[Run]
Filename: "{app}\main.exe"; Description: "Launch SwinANA"; Flags: nowait postinstall skipifsilent