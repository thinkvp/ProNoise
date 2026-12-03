; ProNoise - Inno Setup script (Inno Setup 6).
; Built by release/make_release.py, which passes /DAppVersion=x.y.z and the
; paths below. Manual build:
;   ISCC.exe /DAppVersion=0.1.0 release\ProNoise.iss

#ifndef AppVersion
  #error Pass /DAppVersion=x.y.z
#endif
#ifndef RootDir
  #define RootDir ".."
#endif
; where the installer is written and README.txt was prepared (make_release.py --dist)
#ifndef DistDir
  #define DistDir RootDir + "\dist"
#endif

#define AppName "ProNoise"
#define Publisher "thinkvp"
#define RepoURL "https://github.com/thinkvp/ProNoise"
; Adobe's shared plug-in folder, scanned by Premiere Pro, After Effects and Media Encoder
; /DTestRoot=<folder>: a dry-run installer that puts everything under that folder instead (the plug-in
; in <folder>\plugin, the rest in <folder>\app), needs no administrator rights, has an identity of its
; own and doesn't ask for Adobe apps to be closed: for checking what gets installed and removed.
#ifdef TestRoot
  #define PluginDir TestRoot + "\plugin"
#else
  #define PluginDir "{commonpf64}\Adobe\Common\Plug-ins\7.0\MediaCore\ProNoise"
#endif

[Setup]
; Keep AppId fixed forever: it ties upgrades and the uninstaller together.
#ifdef TestRoot
AppId={{7D97C1C5-5B16-442D-80F2-43752B91343D}
AppName={#AppName} (install test)
#else
AppId={{0504D533-B513-460D-886D-350FE17E43A6}
AppName={#AppName}
#endif
AppVersion={#AppVersion}
AppVerName={#AppName} {#AppVersion}
AppPublisher={#Publisher}
AppPublisherURL={#RepoURL}
AppSupportURL={#RepoURL}/issues
AppUpdatesURL={#RepoURL}/releases
VersionInfoVersion={#AppVersion}
VersionInfoProductName={#AppName}
VersionInfoCompany={#Publisher}
#ifdef TestRoot
DefaultDirName={#TestRoot}\app
#else
DefaultDirName={autopf}\thinkvp\ProNoise
#endif
DisableDirPage=yes
DisableProgramGroupPage=yes
DisableReadyPage=no
#ifdef TestRoot
PrivilegesRequired=lowest
#else
PrivilegesRequired=admin
#endif
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
MinVersion=10.0
LicenseFile={#RootDir}\LICENSE
OutputDir={#DistDir}
#ifdef TestRoot
OutputBaseFilename=ProNoise-v{#AppVersion}-setup-test
#else
OutputBaseFilename=ProNoise-v{#AppVersion}-setup
#endif
Compression=lzma2/max
SolidCompression=yes
WizardStyle=modern
UninstallDisplayName={#AppName}
UninstallDisplayIcon={app}\unins000.exe

[Files]
Source: "{#RootDir}\plugin\build\ProNoise.aex"; DestDir: "{#PluginDir}"; Flags: ignoreversion
Source: "{#DistDir}\README.txt"; DestDir: "{app}"; Flags: ignoreversion isreadme
Source: "{#RootDir}\LICENSE"; DestDir: "{app}"; DestName: "LICENSE.txt"; Flags: ignoreversion
Source: "{#RootDir}\THIRD_PARTY_NOTICES.md"; DestDir: "{app}"; Flags: ignoreversion

[UninstallDelete]
Type: dirifempty; Name: "{#PluginDir}"

[Messages]
FinishedLabel=Setup has installed [name] on your computer.%n%nIn Premiere Pro: Effects > Video Effects > ProNoise > ProNoise.

[Code]
// FILE_ATTRIBUTE_REPARSE_POINT is predefined by Inno Setup.
const
  INVALID_FILE_ATTRIBUTES = $FFFFFFFF;

function GetFileAttributes(lpFileName: String): Cardinal;
  external 'GetFileAttributesW@kernel32.dll stdcall';

function IsProcessRunning(const ExeName: String): Boolean;
var
  Locator, Service, Procs: Variant;
begin
  Result := False;
  try
    Locator := CreateOleObject('WbemScripting.SWbemLocator');
    Service := Locator.ConnectServer('.', 'root\cimv2');
    Procs := Service.ExecQuery(Format('SELECT ProcessId FROM Win32_Process WHERE Name="%s"', [ExeName]));
    Result := Procs.Count > 0;
  except
    Result := False;
  end;
end;

function RunningAdobeApp(): String;
begin
  Result := '';
  if IsProcessRunning('Adobe Premiere Pro.exe') then Result := 'Premiere Pro'
  else if IsProcessRunning('AfterFX.exe') then Result := 'After Effects'
  else if IsProcessRunning('Adobe Media Encoder.exe') then Result := 'Media Encoder';
end;

// The plug-in file is locked while an Adobe app has it loaded.
function AdobeAppsClosed(const Action: String): Boolean;
var
  App: String;
begin
  Result := True;
  App := RunningAdobeApp();
  while App <> '' do
  begin
    if MsgBox('Please close ' + App + ' to ' + Action + ' {#AppName}.' + #13#10#13#10 +
              'Click Retry when it is closed, or Cancel to stop.', mbError, MB_RETRYCANCEL) = IDCANCEL then
    begin
      Result := False;
      exit;
    end;
    App := RunningAdobeApp();
  end;
end;

// A development setup links the plug-in folder to a build directory (plugin\install.bat): leave it alone.
function PluginDirIsLink(): Boolean;
var
  Attr: Cardinal;
begin
  Attr := GetFileAttributes(ExpandConstant('{#PluginDir}'));
  Result := (Attr <> INVALID_FILE_ATTRIBUTES) and ((Attr and FILE_ATTRIBUTE_REPARSE_POINT) <> 0);
end;

function InitializeSetup(): Boolean;
begin
  Result := False;
  if PluginDirIsLink() then
  begin
    MsgBox(ExpandConstant('{#PluginDir}') + ' is a link to a development build.' + #13#10 +
           'Remove it first to install the release version.', mbError, MB_OK);
    exit;
  end;
#ifdef TestRoot
  Result := True;
#else
  Result := AdobeAppsClosed('install');
#endif
end;

function InitializeUninstall(): Boolean;
begin
  Result := False;
  if PluginDirIsLink() then
  begin
    MsgBox(ExpandConstant('{#PluginDir}') + ' is a link to a development build; not uninstalling.', mbError, MB_OK);
    exit;
  end;
#ifdef TestRoot
  Result := True;
#else
  Result := AdobeAppsClosed('uninstall');
#endif
end;
