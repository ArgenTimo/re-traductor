; Windows installer for CallSubs (DL-97), built by scripts/build-windows.ps1 with Inno Setup 6:
;   iscc /DAppVersion=0.1.0 /DSourceDir=dist\CallSubs packaging\windows\callsubs.iss
; Per-user install (no administrator rights), Start menu and optional desktop shortcut, uninstaller.
; Models are not inside: the app downloads them on the first start. VB-Audio Virtual Cable (needed only
; for dubbing) may not be redistributed, so the last page offers to open its download page instead.

#ifndef AppVersion
  #define AppVersion "0.0.0"
#endif
#ifndef SourceDir
  #define SourceDir "..\..\dist\CallSubs"
#endif

[Setup]
AppId={{8C1B2E4A-6F0D-4C59-9C7E-3F1A2B5D7E91}
AppName=CallSubs
AppVersion={#AppVersion}
AppPublisher=CallSubs
AppPublisherURL=https://itch.io
DefaultDirName={localappdata}\Programs\CallSubs
DefaultGroupName=CallSubs
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
MinVersion=10.0.19041
OutputDir=..\..\dist
OutputBaseFilename=CallSubs-{#AppVersion}-windows-setup
SetupIconFile=..\icons\callsubs.ico
UninstallDisplayIcon={app}\CallSubs.exe
Compression=lzma2/max
SolidCompression=yes
WizardStyle=modern
CloseApplications=yes

[Languages]
Name: "en"; MessagesFile: "compiler:Default.isl"
Name: "ru"; MessagesFile: "compiler:Languages\Russian.isl"
Name: "uk"; MessagesFile: "compiler:Languages\Ukrainian.isl"
Name: "pl"; MessagesFile: "compiler:Languages\Polish.isl"
Name: "de"; MessagesFile: "compiler:Languages\German.isl"
Name: "es"; MessagesFile: "compiler:Languages\Spanish.isl"
Name: "fr"; MessagesFile: "compiler:Languages\French.isl"
Name: "it"; MessagesFile: "compiler:Languages\Italian.isl"
Name: "pt"; MessagesFile: "compiler:Languages\BrazilianPortuguese.isl"
Name: "tr"; MessagesFile: "compiler:Languages\Turkish.isl"
Name: "ja"; MessagesFile: "compiler:Languages\Japanese.isl"

#include "locales\messages.iss"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"

[Files]
Source: "{#SourceDir}\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{group}\CallSubs"; Filename: "{app}\CallSubs.exe"
Name: "{group}\{cm:UninstallProgram,CallSubs}"; Filename: "{uninstallexe}"
Name: "{autodesktop}\CallSubs"; Filename: "{app}\CallSubs.exe"; Tasks: desktopicon

[Run]
Filename: "{app}\CallSubs.exe"; Description: "{cm:LaunchProgram,CallSubs}"; Flags: nowait postinstall skipifsilent
Filename: "https://vb-audio.com/Cable/"; Description: "{cm:Cable}"; Flags: shellexec postinstall skipifsilent unchecked

[UninstallRun]
Filename: "{app}\callsubs-cli.exe"; Parameters: "ctl quit"; Flags: runhidden skipifdoesntexist; RunOnceId: "StopCallSubs"
