@echo off
rem ============================================================================
rem NeuralRadiosity with diffuse GI from the table baked offline, on a scene that
rem stands still, on the Vulkan backend (Windows).
rem Thin wrapper around run_baked.bat: same arguments, same scene menu.
rem
rem   run_baked_vulkan.bat                interactive: pick one of the scenes that have a table, then
rem                                       camera animation and Mirror Albedo
rem   run_baked_vulkan.bat bathroom       the static scene with its table
rem   run_baked_vulkan.bat sponza --camera-anim off --mirror-albedo off
rem
rem Uses the Vulkan-enabled build tree (build\windows-vs2022-vk) and GPU 0
rem (the RTX; GPU 1 is the AMD iGPU). Override with NCR_BUILD_DIR / NCR_GPU.
rem ============================================================================
setlocal
if not defined NCR_BUILD_DIR set "NCR_BUILD_DIR=build\windows-vs2022-vk"
if not defined NCR_GPU set "NCR_GPU=0"
set "NCR_BAKED_DEVICE=vulkan"
call "%~dp0run_baked.bat" %* --gpu %NCR_GPU%
endlocal
