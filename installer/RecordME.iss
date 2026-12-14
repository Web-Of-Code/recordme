; Inno Setup 6 script for RecordME. Build with installer/build.ps1 (it runs PyInstaller,
; checks the bundle for licensed content, then compiles this script).
; Per-user install (no admin prompt). Sources come only from dist\RecordME.

#ifndef AppVersion
  #define AppVersion "1.0.0"
#endif

[Setup]
AppId={{6C1C9E59-3B0A-4E8B-9F38-4D2B0F6A7E21}
AppName=RecordME
AppVersion={#AppVersion}
AppPublisher=RecordME
DefaultDirName={localappdata}\Programs\RecordME
DefaultGroupName=RecordME
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
OutputDir=..\dist\installer
OutputBaseFilename=RecordME-Setup-{#AppVersion}
SetupIconFile=..\assets\RecordME.ico
UninstallDisplayIcon={app}\RecordME.exe
UninstallDisplayName=RecordME
Compression=lzma2/max
SolidCompression=yes
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
WizardStyle=modern

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"
Name: "french"; MessagesFile: "compiler:Languages\French.isl"
Name: "spanish"; MessagesFile: "compiler:Languages\Spanish.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"; Flags: unchecked

[Files]
Source: "..\dist\RecordME\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{group}\RecordME"; Filename: "{app}\RecordME.exe"; IconFilename: "{app}\RecordME.exe"
Name: "{group}\{cm:UninstallProgram,RecordME}"; Filename: "{uninstallexe}"
Name: "{userdesktop}\RecordME"; Filename: "{app}\RecordME.exe"; Tasks: desktopicon

[Run]
Filename: "{app}\RecordME.exe"; Description: "{cm:LaunchProgram,RecordME}"; Flags: nowait postinstall skipifsilent

; User data (~\.recordme settings and presets, ~\Music\RecordME projects) is left in place
; on uninstall on purpose: it holds the user's recordings.
