@echo off
setlocal enabledelayedexpansion

rem ============================================================================
rem NeuralRadiosity with diffuse GI from the table baked offline, on a scene that
rem stands still (Windows / D3D12 backend; run_baked_vulkan.bat is the Vulkan twin).
rem
rem The same as "run.bat ncr <scene> --diffuse-gi baked", with the choices that
rem this mode fixes taken out: the script is ncr, the scene's objects and lights
rem do not move, only scenes whose table has been baked (bake_gi.bat) are
rem offered, and the online training schedule is always on (run.bat's default;
rem this script has no switch for it). The other choices are run.bat's.
rem
rem Usage:
rem   run_baked.bat                    interactive: pick one of the scenes that have a table, then
rem                                    choose camera animation and Mirror Albedo as in run.bat
rem   run_baked.bat <scene>            e.g. run_baked.bat bathroom
rem                                    (a leading "ncr", as for run.bat, is accepted and ignored)
rem   Options: --width/-w N   --height/-h N   --gpu N
rem            --camera-anim on|off     the camera follows its path (default on); off: nothing moves
rem                                     and the camera is free
rem            --mirror-albedo on|off   NeuralRadiosity's Mirror Albedo (default on)
rem            --rhs-glossy-bounces N   as for run.bat (2 with the table)
rem   An option given on the command line is not asked for in interactive mode.
rem
rem Which file runs:
rem   - the static scene file (scene-v4.pyscene) where the scene has one. With
rem     camera animation on, the camera travels the path of the scene's animated
rem     variant: the static file carries that path and adds it when
rem     NCR_STATIC_CAMERA_PATH=1, which this script sets. The objects and lights
rem     that move in the animated variant stay where the static file has them.
rem   - otherwise the animated one (scene-animation.pyscene), which is what the
rem     table of such a scene was baked for. Only the camera moves in those files.
rem   "anim" is refused: a scene with a static file has no table for its animated one.
rem
rem The table is <scene file>.dgi next to the scene file. A scene without one is
rem not offered; bake it first: bake_gi.bat <scene> [anim].
rem
rem   Set NCR_RUN_DRYRUN=1 to print the command without launching.
rem   Set NCR_BUILD_DIR to launch another build tree (default build\windows-vs2022).
rem   NCR_BAKED_DEVICE (d3d12 | vulkan) is how run_baked_vulkan.bat picks the backend.
rem ============================================================================

set "ROOT=%~dp0"
set "SCENE_ROOT=%ROOT%media\scenes"
set "DEVICE=d3d12"
if defined NCR_BAKED_DEVICE set "DEVICE=%NCR_BAKED_DEVICE%"
set "SCENE_NAME="
set "SCENE_INTERACTIVE="
set "CAMERA_ANIM="
set "MIRROR_ALBEDO="
set "PASS_ARGS="

rem ---------------------------------------------------------------------------
rem Argument parsing.
rem ---------------------------------------------------------------------------
:argloop
if "%~1"=="" goto argdone
set "A=%~1"
if /i "%A%"=="ncr"        ( shift & goto argloop )
if /i "%A%"=="static"     ( shift & goto argloop )
if /i "%A%"=="v4"         ( shift & goto argloop )
if /i "%A%"=="anim"       goto no_anim
if /i "%A%"=="animation"  goto no_anim
if /i "%A%"=="--width"    ( set "PASS_ARGS=!PASS_ARGS! --width %~2" & shift & shift & goto argloop )
if /i "%A%"=="-w"         ( set "PASS_ARGS=!PASS_ARGS! --width %~2" & shift & shift & goto argloop )
if /i "%A%"=="--height"   ( set "PASS_ARGS=!PASS_ARGS! --height %~2" & shift & shift & goto argloop )
if /i "%A%"=="-h"         ( set "PASS_ARGS=!PASS_ARGS! --height %~2" & shift & shift & goto argloop )
if /i "%A%"=="--gpu"      ( set "PASS_ARGS=!PASS_ARGS! --gpu %~2" & shift & shift & goto argloop )
if /i "%A%"=="--rhs-glossy-bounces" ( set "PASS_ARGS=!PASS_ARGS! --rhs-glossy-bounces %~2" & shift & shift & goto argloop )
if /i "%A%"=="--camera-anim"        ( set "CAMERA_ANIM=%~2" & shift & shift & goto argloop )
if /i "%A%"=="--mirror-albedo"      ( set "MIRROR_ALBEDO=%~2" & shift & shift & goto argloop )
if /i "%A%"=="--diffuse-gi" goto fixed_option
if /i "%A%"=="--train-schedule" goto fixed_option
if /i "%A%"=="--device"     goto fixed_option
if /i "%A%"=="-d"           goto fixed_option
if "%A:~0,1%"=="-" (
    echo Unknown option: %A%
    exit /b 1
)
if not defined SCENE_NAME ( set "SCENE_NAME=%A%" & shift & goto argloop )
echo Unknown argument: %A% ^(this script takes one scene; the script is always ncr^)
exit /b 1

:no_anim
echo Error: run_baked runs scenes whose objects and lights stand still; it has no animated variant.
echo For an animated scene with the diffuse network use: run.bat ncr ^<scene^> anim
exit /b 1

:fixed_option
echo Error: %A% is fixed by this script ^(diffuse GI: baked; training schedule: on; backend: %DEVICE%^).
echo run_baked.bat is the D3D12 launcher, run_baked_vulkan.bat the Vulkan one.
exit /b 1

:argdone

rem ---------------------------------------------------------------------------
rem The scenes that can run: those whose scene file has its table next to it.
rem The scene file is the static one where there is one, else the animated one.
rem ---------------------------------------------------------------------------
if not exist "%SCENE_ROOT%" (
    echo Error: scene directory not found: %SCENE_ROOT%
    exit /b 1
)
set COUNT=0
for /d %%D in ("%SCENE_ROOT%\*") do (
    set "F="
    if exist "%%D\scene-v4.pyscene" (
        set "F=scene-v4.pyscene"
    ) else if exist "%%D\scene-animation.pyscene" (
        set "F=scene-animation.pyscene"
    )
    if defined F if exist "%%D\!F!.dgi" (
        set /a COUNT+=1
        set "SCENE_!COUNT!=%%~nxD"
        set "FILE_!COUNT!=!F!"
    )
)
if %COUNT% EQU 0 (
    echo Error: no scene under %SCENE_ROOT% has a baked diffuse GI table.
    echo Bake one first: bake_gi.bat ^<scene^> [anim]
    exit /b 1
)

rem ---------------------------------------------------------------------------
rem Scene selection (menu when no scene was given).
rem ---------------------------------------------------------------------------
if defined SCENE_NAME goto scene_given
set "SCENE_INTERACTIVE=1"
echo Scenes with a baked diffuse GI table:
for /l %%i in (1,1,%COUNT%) do (
    echo   [%%i] !SCENE_%%i!
)
echo.
set "CHOICE="
set /p CHOICE="Select scene [1]: "
if defined CHOICE set "CHOICE=!CHOICE: =!"
if not defined CHOICE set "CHOICE=1"
set "NUMCHK=!CHOICE!"
for %%d in (0 1 2 3 4 5 6 7 8 9) do if defined NUMCHK set "NUMCHK=!NUMCHK:%%d=!"
if defined NUMCHK (
    rem a name
    set "SCENE_NAME=!CHOICE!"
) else (
    if !CHOICE! GEQ 1 if !CHOICE! LEQ %COUNT% for %%i in (!CHOICE!) do set "SCENE_NAME=!SCENE_%%i!"
    if not defined SCENE_NAME (
        echo Error: there is no scene [!CHOICE!]
        exit /b 1
    )
)
:scene_given

set "SCENE_FILE="
for /l %%i in (1,1,%COUNT%) do (
    if /i "!SCENE_NAME!"=="!SCENE_%%i!" (
        set "SCENE_NAME=!SCENE_%%i!"
        set "SCENE_FILE=!FILE_%%i!"
    )
)
if not defined SCENE_FILE (
    if exist "%SCENE_ROOT%\!SCENE_NAME!\scene-v4.pyscene" (
        echo Error: !SCENE_NAME! has no diffuse GI table ^(media\scenes\!SCENE_NAME!\scene-v4.pyscene.dgi^).
        echo Bake it first: bake_gi.bat !SCENE_NAME!
    ) else if exist "%SCENE_ROOT%\!SCENE_NAME!\scene-animation.pyscene" (
        echo Error: !SCENE_NAME! has no diffuse GI table ^(media\scenes\!SCENE_NAME!\scene-animation.pyscene.dgi^).
        echo Bake it first: bake_gi.bat !SCENE_NAME! anim
    ) else (
        echo Error: unknown scene '!SCENE_NAME!'. Scenes with a table:
        for /l %%i in (1,1,%COUNT%) do echo   !SCENE_%%i!
    )
    exit /b 1
)
set "VARIANT=static"
if /i "!SCENE_FILE!"=="scene-animation.pyscene" set "VARIANT=anim"

rem ---------------------------------------------------------------------------
rem Camera animation and Mirror Albedo: asked as run.bat asks them, when the
rem scene was picked from the menu and the option was not given on the command
rem line. (run.bat's third question, the training schedule, is left out on
rem purpose: it stays on.)
rem ---------------------------------------------------------------------------
if not defined SCENE_INTERACTIVE goto options_done
if not defined CAMERA_ANIM (
    set "CAM_CHOICE="
    set /p CAM_CHOICE="Camera animation: [1] on  [2] off [1]: "
    if defined CAM_CHOICE set "CAM_CHOICE=!CAM_CHOICE: =!"
    if "!CAM_CHOICE!"=="2" ( set "CAMERA_ANIM=off" ) else ( set "CAMERA_ANIM=on" )
)
if not defined MIRROR_ALBEDO (
    set "MIRROR_CHOICE="
    set /p MIRROR_CHOICE="Mirror Albedo: [1] on  [2] off [1]: "
    if defined MIRROR_CHOICE set "MIRROR_CHOICE=!MIRROR_CHOICE: =!"
    if "!MIRROR_CHOICE!"=="2" ( set "MIRROR_ALBEDO=off" ) else ( set "MIRROR_ALBEDO=on" )
)
:options_done

rem ---------------------------------------------------------------------------
rem The camera path. An animated file has it and run.bat's --camera-anim switches
rem it; a static file adds it only when NCR_STATIC_CAMERA_PATH=1 (a value left in
rem the calling shell does not count).
rem ---------------------------------------------------------------------------
if not defined CAMERA_ANIM set "CAMERA_ANIM=on"
for %%v in (1 true yes) do if /i "!CAMERA_ANIM!"=="%%v" set "CAMERA_ANIM=on"
for %%v in (0 false no) do if /i "!CAMERA_ANIM!"=="%%v" set "CAMERA_ANIM=off"
if /i not "!CAMERA_ANIM!"=="on" if /i not "!CAMERA_ANIM!"=="off" (
    echo Error: --camera-anim takes on or off, not '!CAMERA_ANIM!'
    exit /b 1
)
set "NCR_STATIC_CAMERA_PATH="
if "!VARIANT!"=="static" if /i "!CAMERA_ANIM!"=="on" set "NCR_STATIC_CAMERA_PATH=1"
if defined NCR_RUN_DRYRUN if defined NCR_STATIC_CAMERA_PATH echo [dryrun] set NCR_STATIC_CAMERA_PATH=1

rem ---------------------------------------------------------------------------
rem Launch through run.bat, which checks the other on / off values.
rem ---------------------------------------------------------------------------
set "OPTION_ARGS="
if defined CAMERA_ANIM set "OPTION_ARGS=!OPTION_ARGS! --camera-anim !CAMERA_ANIM!"
if defined MIRROR_ALBEDO set "OPTION_ARGS=!OPTION_ARGS! --mirror-albedo !MIRROR_ALBEDO!"

call "%ROOT%run.bat" ncr "!SCENE_NAME!" !VARIANT! --diffuse-gi baked -d %DEVICE%!OPTION_ARGS!!PASS_ARGS!
exit /b !ERRORLEVEL!
