@echo off
setlocal enabledelayedexpansion

rem ============================================================================
rem Offline bake of NeuralRadiosity's diffuse GI table (run.bat ... --diffuse-gi baked).
rem
rem Usage:
rem   bake_gi.bat <scene> [anim]       e.g. bake_gi.bat bathroom
rem   Options: --device/-d d3d12|vulkan   backend (default vulkan)
rem            --resolution N             finest cells along the scene's longest axis (default 1024, the most there is)
rem            --samples N                bake length: samples per finest cell in the last pass (default 8000)
rem            --time T                   scene time in seconds the scene is baked at (default 0)
rem            --max-value N              upper bound of one sample's value (default none). For a scene whose table
rem                                       shows bright dots: single samples far above anything lit directly. The
rem                                       bound must lie above the scene's brightest lit surface, or that gets darker.
rem            --pool-only                bake only the training sample pool (^<scene file^>.gsp), which is also baked
rem                                       after the table: glossy surface points seen from the camera's path, from
rem                                       which the pass takes its training samples without tracing a ray. It takes
rem                                       seconds; bake it again after changing geometry or materials.
rem            --upgrade                  bake nothing: rewrite a table file of an older version in the current
rem                                       one (same values, a fraction of the size; the old file is kept as
rem                                       ^<scene file^>.dgi.v3). A run reads an old file too, and packs it at every start.
rem
rem The table is written next to the scene file (<scene file>.dgi) and read from there by
rem every later run with --diffuse-gi baked. Bake again after changing geometry or lights.
rem The scene is baked as it is at one time; only the camera may move afterwards.
rem Set NCR_BUILD_DIR=build\windows-vs2022-vk to use the other build tree.
rem ============================================================================

set "ROOT=%~dp0"
if not defined NCR_BUILD_DIR set "NCR_BUILD_DIR=build\windows-vs2022"
set "BIN=%ROOT%%NCR_BUILD_DIR%\bin\Release\Mogwai.exe"
if not exist "%BIN%" (
    echo Error: Mogwai.exe not found at %BIN%
    exit /b 1
)

set "SCENE_NAME="
set "VARIANT="
set "DEVICE=vulkan"
set "RESOLUTION="
set "SAMPLES="
set "MAXVALUE="
set "NCR_GI_TIME="
set "NCR_GI_PROPS="
set "POOLONLY="
set "UPGRADE="

:argloop
if "%~1"=="" goto argsdone
set "A=%~1"
if /i "%A%"=="-d"           ( set "DEVICE=%~2" & shift & shift & goto argloop )
if /i "%A%"=="--device"     ( set "DEVICE=%~2" & shift & shift & goto argloop )
if /i "%A%"=="--resolution" ( set "RESOLUTION=%~2" & shift & shift & goto argloop )
if /i "%A%"=="--samples"    ( set "SAMPLES=%~2" & shift & shift & goto argloop )
if /i "%A%"=="--time"       ( set "NCR_GI_TIME=%~2" & shift & shift & goto argloop )
if /i "%A%"=="--max-value"  ( set "MAXVALUE=%~2" & shift & shift & goto argloop )
if /i "%A%"=="--pool-only"  ( set "POOLONLY=1" & shift & goto argloop )
if /i "%A%"=="--upgrade"    ( set "UPGRADE=1" & shift & goto argloop )
if /i "%A%"=="anim"         ( set "VARIANT=anim" & shift & goto argloop )
if /i "%A%"=="animation"    ( set "VARIANT=anim" & shift & goto argloop )
if /i "%A%"=="static"       ( set "VARIANT=" & shift & goto argloop )
if /i "%A%"=="v4"           ( set "VARIANT=" & shift & goto argloop )
if not defined SCENE_NAME   ( set "SCENE_NAME=%A%" & shift & goto argloop )
echo Unknown argument: %A%
exit /b 1
:argsdone

if not defined SCENE_NAME (
    echo Usage: bake_gi.bat ^<scene^> [anim] [-d d3d12^|vulkan] [--resolution N] [--samples N] [--time T] [--max-value N]
    exit /b 1
)

set "SCENE_BASE=%ROOT%media\scenes\%SCENE_NAME%"
set "SCENE_FILE="
if not "%VARIANT%"=="anim" if exist "%SCENE_BASE%\scene-v4.pyscene" set "SCENE_FILE=%SCENE_BASE%\scene-v4.pyscene"
if not defined SCENE_FILE if exist "%SCENE_BASE%\scene-animation.pyscene" set "SCENE_FILE=%SCENE_BASE%\scene-animation.pyscene"
if not defined SCENE_FILE (
    echo Error: no pyscene found in %SCENE_BASE%
    exit /b 1
)

set "PROPS="
if defined RESOLUTION set "PROPS='diffuseCacheResolution': %RESOLUTION%"
if defined SAMPLES (
    if defined PROPS set "PROPS=!PROPS!, "
    set "PROPS=!PROPS!'diffuseCacheSamplesPerCell': %SAMPLES%"
)
if defined MAXVALUE (
    if defined PROPS set "PROPS=!PROPS!, "
    set "PROPS=!PROPS!'diffuseCacheMaxValue': %MAXVALUE%"
)
if defined PROPS set "NCR_GI_PROPS={!PROPS!}"
set "NCR_GI_SCENE=%SCENE_FILE%"

echo ============================================
echo  Bake   : diffuse GI table
echo  Scene  : %SCENE_FILE%
echo  Table  : %SCENE_FILE%.dgi
echo  Device : %DEVICE%
if defined NCR_GI_PROPS echo  Options: !NCR_GI_PROPS!
if defined NCR_GI_TIME echo  Time   : !NCR_GI_TIME! s
echo ============================================

pushd "%ROOT%"
set "RESULT=0"
if defined UPGRADE (
    if not exist "%SCENE_FILE%.dgi" (
        popd
        echo Error: no table: %SCENE_FILE%.dgi
        exit /b 1
    )
    set "NCR_GI_UPGRADE=1"
    "%BIN%" --headless --device-type %DEVICE% --script "%ROOT%scripts\bake_diffuse_gi.py"
    set "RESULT=!ERRORLEVEL!"
    popd
    exit /b !RESULT!
)
if not defined POOLONLY (
    "%BIN%" --headless --device-type %DEVICE% --script "%ROOT%scripts\bake_diffuse_gi.py"
    set "RESULT=!ERRORLEVEL!"
)
if not exist "%SCENE_FILE%.dgi" (
    popd
    echo Error: no table: %SCENE_FILE%.dgi
    exit /b 1
)
rem The training sample pool: walks from points along the camera's path. A static scene file has the
rem path of its animated variant behind this variable (scene-v4.pyscene).
set "NCR_GI_POOL=1"
set "NCR_STATIC_CAMERA_PATH=1"
set "NCR_GI_PROPS="
"%BIN%" --headless --device-type %DEVICE% --script "%ROOT%scripts\bake_diffuse_gi.py"
if not "!ERRORLEVEL!"=="0" set "RESULT=!ERRORLEVEL!"
popd
if not exist "%SCENE_FILE%.gsp" (
    echo Error: the bake wrote no training sample pool.
    exit /b 1
)
exit /b %RESULT%
