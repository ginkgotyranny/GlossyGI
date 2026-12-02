if(NOT (FALCOR_HAS_NRD AND (FALCOR_HAS_D3D12 OR FALCOR_HAS_VULKAN)))
    return()
endif()

add_plugin(NRDPass)

target_sources(NRDPass PRIVATE
    NRDPass.cpp
    NRDPass.h
    PackRadiance.cs.slang
)

target_link_libraries(NRDPass PRIVATE nrd)

if(FALCOR_HAS_VULKAN)
    find_package(Vulkan REQUIRED)
    target_link_libraries(NRDPass PRIVATE Vulkan::Vulkan)
endif()

# Vulkan on Windows: the SPIR-V embedded in the packman NRD.dll was compiled with NRD_USE_OCT_NORMAL_ENCODING=0, i.e. it
# reads the normal from .xyz and the roughness from .w of IN_NORMAL_ROUGHNESS. Falcor writes that texture octahedral
# (normal in .xy, linear roughness in .z: GBufferRT, PathTracer's NRD helpers, PackRadiance), and the D3D12 path compiles
# NRD with NRD_USE_OCT_NORMAL_ENCODING=1. With the embedded SPIR-V NRD saw wrong normals and roughness 0 everywhere, and
# glossy surfaces stayed grainy. So compile NRD's shader sources to SPIR-V the way NRD's own build does (DXC, descriptor
# set 0, register shifts below), but with the octahedral encoding, into shaders/nrd/spirv; NRDPass uses these. The Linux
# libNRD.so was built with the octahedral encoding and keeps using its embedded SPIR-V.
if(FALCOR_WINDOWS)
    set(nrd_shader_dir ${CMAKE_SOURCE_DIR}/external/packman/nrd/Shaders)
    set(nrd_dxc ${CMAKE_SOURCE_DIR}/external/packman/dxcompiler/bin/x64/dxc.exe)
    if(EXISTS ${nrd_dxc} AND EXISTS ${nrd_shader_dir}/Source)
        # Register shifts per HLSL register class; NRDPass checks them against nrd::LibraryDesc::spirvBindingOffsets.
        set(nrd_spirv_sampler_offset 100)
        set(nrd_spirv_texture_offset 200)
        set(nrd_spirv_constant_buffer_offset 300)
        set(nrd_spirv_storage_offset 400)
        set(nrd_defines -D NRD_COMPILER_DXC=1 -D NRD_USE_OCT_NORMAL_ENCODING=1 -D NRD_USE_MATERIAL_ID=0)
        set(nrd_spirv_dir ${FALCOR_SHADER_OUTPUT_DIRECTORY}/nrd/spirv)
        set(nrd_dxil_dir ${FALCOR_SHADER_OUTPUT_DIRECTORY}/nrd/dxil)
        file(GLOB nrd_sources CONFIGURE_DEPENDS ${nrd_shader_dir}/Source/*.cs.hlsl)
        file(GLOB_RECURSE nrd_headers CONFIGURE_DEPENDS ${nrd_shader_dir}/*.hlsli)
        set(nrd_compiled_files "")
        foreach(src ${nrd_sources})
            # File name as in nrd::PipelineDesc::shaderFileName, e.g. REBLUR_Diffuse_Blur.cs
            get_filename_component(name ${src} NAME_WLE)
            if(FALCOR_HAS_VULKAN)
                set(dst ${nrd_spirv_dir}/${name}.spv)
                add_custom_command(
                    OUTPUT ${dst}
                    COMMAND ${CMAKE_COMMAND} -E make_directory ${nrd_spirv_dir}
                    COMMAND ${nrd_dxc} -spirv -T cs_6_0 -E main
                        -fvk-s-shift ${nrd_spirv_sampler_offset} 0
                        -fvk-t-shift ${nrd_spirv_texture_offset} 0
                        -fvk-b-shift ${nrd_spirv_constant_buffer_offset} 0
                        -fvk-u-shift ${nrd_spirv_storage_offset} 0
                        ${nrd_defines} -Fo ${dst} ${src}
                    DEPENDS ${src} ${nrd_headers}
                    COMMENT "NRDPass: Compiling ${name} to SPIR-V"
                    VERBATIM
                )
                list(APPEND nrd_compiled_files ${dst})
            endif()
            if(FALCOR_HAS_D3D12)
                set(dst ${nrd_dxil_dir}/${name}.dxil)
                add_custom_command(
                    OUTPUT ${dst}
                    COMMAND ${CMAKE_COMMAND} -E make_directory ${nrd_dxil_dir}
                    COMMAND ${nrd_dxc} -T cs_6_0 -E main ${nrd_defines} -Fo ${dst} ${src}
                    DEPENDS ${src} ${nrd_headers}
                    COMMENT "NRDPass: Compiling ${name} to DXIL"
                    VERBATIM
                )
                list(APPEND nrd_compiled_files ${dst})
            endif()
        endforeach()
        add_custom_target(NRDPassShaders DEPENDS ${nrd_compiled_files})
        set_target_properties(NRDPassShaders PROPERTIES FOLDER "RenderPasses")
        add_dependencies(NRDPass NRDPassShaders)
        if(FALCOR_HAS_VULKAN)
            target_compile_definitions(NRDPass PRIVATE
                NRDPASS_SPIRV_DIR="shaders/nrd/spirv"
                NRDPASS_SPIRV_SAMPLER_OFFSET=${nrd_spirv_sampler_offset}
                NRDPASS_SPIRV_TEXTURE_OFFSET=${nrd_spirv_texture_offset}
                NRDPASS_SPIRV_CONSTANT_BUFFER_OFFSET=${nrd_spirv_constant_buffer_offset}
                NRDPASS_SPIRV_STORAGE_OFFSET=${nrd_spirv_storage_offset}
            )
        endif()
        if(FALCOR_HAS_D3D12)
            target_compile_definitions(NRDPass PRIVATE NRDPASS_DXIL_DIR="shaders/nrd/dxil")
        endif()
    else()
        message(WARNING "NRDPass: ${nrd_dxc} or ${nrd_shader_dir}/Source missing; on Vulkan NRD uses the SPIR-V embedded in NRD.dll, which expects UNORM normals instead of Falcor's octahedral ones.")
    endif()
endif()

if(FALCOR_LINUX)
    add_custom_command(TARGET NRDPass POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            $<TARGET_FILE:nrd>
            ${FALCOR_OUTPUT_DIRECTORY}/libNRD.so.3.1.0
        COMMAND ${CMAKE_COMMAND} -E create_symlink
            libNRD.so.3.1.0
            ${FALCOR_OUTPUT_DIRECTORY}/libNRD.so
    )
endif()

target_copy_shaders(NRDPass RenderPasses/NRDPass)

target_source_group(NRDPass "RenderPasses")
