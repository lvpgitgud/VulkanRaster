#define TINYGLTF_IMPLEMENTATION
#define STB_IMAGE_IMPLEMENTATION
#define STB_IMAGE_WRITE_IMPLEMENTATION
#define VMA_DYNAMIC_VULKAN_FUNCTIONS 1
#define VMA_IMPLEMENTATION
#define VMA_LEAK_LOG_FORMAT(format, ...)                                                                               \
  {                                                                                                                    \
    printf((format), __VA_ARGS__);                                                                                     \
    printf("\n");}

#include <glm/glm.hpp>
#include <glm/gtc/type_ptr.hpp>
#include <imgui/imgui.h>
#include <imgui/backends/imgui_impl_vulkan.h>


#include "shaders/shaderio.h"

// Pre-compiled shaders
#include "_autogen/sky_simple.slang.h"  // from nvpro_core2
#include "_autogen/tonemapper.slang.h"  //   "    "
#include "_autogen/foundation.slang.h"  // Local shader
//#include <vk_mem_alloc.h>
#include <nvgui/camera.hpp>
#include <nvapp/application.hpp>
#include <nvaftermath/aftermath.hpp>      
#include <nvvk/staging.hpp>
#include <nvvk/helpers.hpp>
#include <nvslang/slang.hpp>
#include <nvgui/sky.hpp>                   // Sky widget
#include <nvgui/tonemapper.hpp>            // Tonemapper widget
#include <nvshaders_host/sky.hpp>          // Sky shader
#include <nvshaders_host/tonemapper.hpp>
#include <nvvk/sampler_pool.hpp>
#include <nvvk/default_structs.hpp>
#include <nvvk/gbuffers.hpp>
#include <nvvk/formats.hpp>
#include <nvutils/camera_manipulator.hpp>  // Camera manipulator
#include <nvvk/graphics_pipeline.hpp>
#include <nvutils/parameter_parser.hpp> 
#include <nvvk/context.hpp> 
#include <nvvk/validation_settings.hpp> 

#include <nvapp/elem_camera.hpp>           // Camera manipulator
#include <nvapp/elem_default_title.hpp>    // Default title element
#include <nvapp/elem_default_menu.hpp>


#include "common/gltf_utils.hpp"
#include "common/path_utils.hpp"
#include "common/utils.hpp" 




class raster : public nvapp::IAppElement
{
  enum
  {
    eImgRendered,
    eImgTonemapped
  };

public:
  raster()           = default;
  ~raster() override = default;

  void onAttach(nvapp::Application* app) override
  {
    //This function is for initialising all the stuff we need to send to Vulkan
    //We will initialise:
    //- VkApp
    //- Allocator
    //- Device
    //- PhysicalDevice
    //- Instance
    //- Slang compiler
    //- Aftermath debug context
    //- The samplerpool
    //- 2 GBuffers(one for the default render, and the other for a tonemapped one
    //- some other initialisation function calls, including:
    //+ Scene( for rendering)
    //+ DescriptorSetLayout
    //+ PipelineLayout
    //- The sky
    //-The tonemapper

    m_app = app;  // The abstract application

    //This is our allocator, it will be the one to allocate resources and stuff for us
    VmaAllocatorCreateInfo allocInfo = {
        .flags            = VMA_ALLOCATOR_CREATE_BUFFER_DEVICE_ADDRESS_BIT,
        .physicalDevice   = app->getPhysicalDevice(),
        .device           = app->getDevice(),
        .instance         = app->getInstance(),
        .vulkanApiVersion = VK_API_VERSION_1_4,
    };  //allocInfo

    m_allocator.init(allocInfo);  //Create our allocator based on the info we want it to allocate

    //Set up the staging uploader
    //The staging uploader will be used for staging buffers and images
    m_stagingUploader.init(&m_allocator, true);  //Tell the staging uploader to use the allocator

    //Set up the Slang compiler
    m_slangCompiler.addSearchPaths(nvsamples::getShaderDirs());
    m_slangCompiler.defaultTarget();
    m_slangCompiler.defaultOptions();
    m_slangCompiler.addOption({slang::CompilerOptionName::DebugInformation,
                               {slang::CompilerOptionValueKind::Int, SLANG_DEBUG_INFO_LEVEL_MAXIMAL}});

#if defined(AFTERMATH_AVAILABLE)
    //callback to report the shader hash to NV_AFTERMATH
    m_slangCompiler.setCompileCallback([&](const std::fileSystem::path& sourcFile, const uint32_t* spirvCode, size_t spirvSize) {
      std::span<const uint32_t> data(spirvCode, spirvSize / sizeof(uint32_t));
      AftermathCrashTracker::getInstance().addShaderBinary(data);
    });
#endif

    //Get the texture sampler to display the Gbuffers
    m_samplerPool.init(app->getDevice());
    VkSampler linearSampler{};
    NVVK_CHECK(m_samplerPool.acquireSampler(linearSampler));
    NVVK_DBG_NAME(linearSampler);

    //GBuffers
    nvvk::GBufferInitInfo gBufferInitInfo{
        .allocator      = &m_allocator,
        .colorFormats   = {VK_FORMAT_R32G32B32A32_SFLOAT, VK_FORMAT_R8G8B8A8_UNORM},
        .depthFormat    = nvvk::findDepthFormat(m_app->getPhysicalDevice()),
        .imageSampler   = linearSampler,
        .descriptorPool = m_app->getTextureDescriptorPool(),
    };

    m_gBuffers.init(gBufferInitInfo);

    createScene();
    createGraphicsDescriptorSetLayout();
    createGraphicsPipelineLayout();
    compileAndCreateGraphicsShaders();
    updateTextures();

    //initialize some default shaders
    m_skySimpleShader.init(&m_allocator, std::span(sky_simple_slang));
    m_toneMapper.init(&m_allocator, std::span(tonemapper_slang));
  }

  void onDetach() override
  {
    NVVK_CHECK(vkQueueWaitIdle(m_app->getQueue(0).queue));  //Wait for the GPU to finish render

    VkDevice device = m_app->getDevice();

    //desroy the descriptor sets, which are the info we send to the shaders 
    m_descrPack.deinit();
    //then the pipeline layout
    vkDestroyPipelineLayout(device, m_graphicPipelineLayout, nullptr);
    //then the shader *ORDER IMPORTANT
    vkDestroyShaderEXT(device, m_vertexShader, nullptr);
    vkDestroyShaderEXT(device, m_fragmentShader, nullptr);

    //Destroy the buffers
    //buffers are used by our allocator, this means that it is in charge of it
    //buffers belong the sceneResource
    m_allocator.destroyBuffer(m_sceneResource.bSceneInfo);
    m_allocator.destroyBuffer(m_sceneResource.bMeshes);
    m_allocator.destroyBuffer(m_sceneResource.bMaterials);
    m_allocator.destroyBuffer(m_sceneResource.bInstances);

    //Destroy the gltf Data
    for(auto& gltfData : m_sceneResource.bGltfDatas)
    {
      m_allocator.destroyBuffer(gltfData);
    }

    //Destroy the textures
    for(auto texture : m_textures)
    {
      m_allocator.destroyImage(texture);
    }
    
    //Destroy the rest of the other stuffs
    m_gBuffers.deinit();
    m_stagingUploader.deinit();
    m_skySimpleShader.deinit();
    m_toneMapper.deinit();
    m_samplerPool.deinit();
    m_allocator.deinit();
  }

  //render ui elements
  void onUIRender() override { 
      namespace PE = nvgui::PropertyEditor;

      if(ImGui::Begin("Viewport"))
      {
          //This is our viewport, it is rendered as a 2D image
          ImGui::Image(ImTextureID(m_gBuffers.getDescriptorSet(eImgTonemapped)), ImGui::GetContentRegionAvail());
      }
      ImGui::End();

      //Settings
      if(ImGui::Begin("Settings"))
      {
        if(ImGui::CollapsingHeader("Camera"))
          nvgui::CameraWidget(m_cameraManip);
      }
      if(ImGui::CollapsingHeader("Scene"))
      {
        ImGui::Checkbox("Use sky", (bool*)&m_sceneResource.sceneInfo.useSky);
        if(m_sceneResource.sceneInfo.useSky)
          nvgui::skySimpleParametersUI(m_sceneResource.sceneInfo.skySimpleParam);
        else
        {
          PE::begin();
          PE::ColorEdit3("Background", (float*)&m_sceneResource.sceneInfo.backgroundColor);
          PE::end();

          //Light
          PE::begin();
          if(m_sceneResource.sceneInfo.punctualLights[0].type == shaderio::GltfLightType::ePoint
             || m_sceneResource.sceneInfo.punctualLights[0].type == shaderio::GltfLightType::eSpot)
          {
            PE::DragFloat3("Light Position", glm::value_ptr(m_sceneResource.sceneInfo.punctualLights[0].position), 1.0F,
                           -20.0F, 20.0F, "%.3f", ImGuiSliderFlags_None, "Position of the light");
          }
          if(m_sceneResource.sceneInfo.punctualLights[0].type == shaderio::GltfLightType::eDirectional 
              || m_sceneResource.sceneInfo.punctualLights[0].type == shaderio::GltfLightType::eSpot)
          {
            PE::SliderFloat3("Light Direction", glm::value_ptr(m_sceneResource.sceneInfo.punctualLights[0].direction),
                           -1.f, 1.f, "%.2f", ImGuiSliderFlags_None, "Direction of the light");
          }

          PE::SliderFloat("Light Intensity", &m_sceneResource.sceneInfo.punctualLights[0].intensity, 0.f, 1000.f,
                          "%.2f", ImGuiSliderFlags_Logarithmic, "Intensity of the light");
          PE::ColorEdit3("Light Color", glm::value_ptr(m_sceneResource.sceneInfo.punctualLights[0].color),
                         ImGuiColorEditFlags_NoInputs, "Color of the light");
          PE::Combo("Light Type", (int*)&m_sceneResource.sceneInfo.punctualLights[0].type, "Point\0Spot\0Directional\0",
                    3, "Type of the light");
          if (m_sceneResource.sceneInfo.punctualLights[0].type == shaderio::GltfLightType::eSpot)
          {
            PE::SliderAngle("Cone Angle", &m_sceneResource.sceneInfo.punctualLights[0].coneAngle, 0.f, 90.f, "%.2f",
                            ImGuiSliderFlags_AlwaysClamp, "Cone angle of the spot light");
            PE::end();
          }
          PE::end();
        }
        if(ImGui::CollapsingHeader("Tonemapper"))
        {
            nvgui::tonemapperWidget(m_toneMapperData);
        }
        ImGui::Separator();
        PE::begin();
        PE::SliderFloat2("Metallic/Roughness Override", glm::value_ptr(m_metallicRoughnessOverride), -0.01f, 1.0f,
                         "%.2f", ImGuiSliderFlags_AlwaysClamp, "Override metallic and roughness factor");
        PE::end();
      
      }
      ImGui::End();
  }
  void onUIMenu() override
  {
      //For rendering the toolbar on top
    bool reload = false; //boolean for hot reloading shaders
      if(ImGui::BeginMenu("Tools"))
      {
        reload |= ImGui::MenuItem("Reload shaders", "F5");
        ImGui::EndMenu();
      }
      reload |= ImGui::IsKeyPressed(ImGuiKey_F5);
      if(reload)
      {
          vkQueueWaitIdle(m_app->getQueue(0).queue);
          compileAndCreateGraphicsShaders();//recompile shaders
      }
  }

  void onResize(VkCommandBuffer cmd, const VkExtent2D& size) { NVVK_CHECK(m_gBuffers.update(cmd, size)); }

  void onRender(VkCommandBuffer cmd) { 
      NVVK_DBG_SCOPE(cmd);

      updateSceneBuffer(cmd);

      rasterScene(cmd);
      postProcess(cmd);
  }


  void rasterScene(VkCommandBuffer cmd) { 
      NVVK_DBG_SCOPE(cmd);

      shaderio::TutoPushConstant pushVal{.sceneInfoAddress = (shaderio::GltfSceneInfo*)m_sceneResource.bSceneInfo.address,
                                         .metallicRoughnessOverride = m_metallicRoughnessOverride};

      const VkPushConstantsInfo pushInfo{.sType      = VK_STRUCTURE_TYPE_PUSH_CONSTANTS_INFO,
                                         .layout     = m_graphicPipelineLayout,
                                         .stageFlags = VK_SHADER_STAGE_ALL_GRAPHICS,
                                         .offset     = 0,
                                         .size       = sizeof(shaderio::TutoPushConstant),
                                         .pValues    = &pushVal};
      //Render the sky if we use it
      if(m_sceneResource.sceneInfo.useSky)
      {
        const glm::mat4& viewMatrix = m_cameraManip->getViewMatrix();
        const glm::mat4& projMatrix = m_cameraManip->getPerspectiveMatrix();
        m_skySimpleShader.runCompute(cmd, m_app->getViewportSize(), viewMatrix, projMatrix,
                                     m_sceneResource.sceneInfo.skySimpleParam, m_gBuffers.getDescriptorImageInfo(eImgRendered));
      
      }

      //Render the 2D image on the gbuffer
      VkRenderingAttachmentInfo colorAttachment = DEFAULT_VkRenderingAttachmentInfo;
      colorAttachment.loadOp = m_sceneResource.sceneInfo.useSky ? VK_ATTACHMENT_LOAD_OP_LOAD : VK_ATTACHMENT_LOAD_OP_CLEAR;
      colorAttachment.imageView = m_gBuffers.getColorImageView(eImgRendered);
      colorAttachment.clearValue = {.color = {m_sceneResource.sceneInfo.backgroundColor.x,
                                              m_sceneResource.sceneInfo.backgroundColor.y,
                                              m_sceneResource.sceneInfo.backgroundColor.z, 1.0f}};

      VkRenderingAttachmentInfo depthAttachment = DEFAULT_VkRenderingAttachmentInfo;
      depthAttachment.imageView                 = m_gBuffers.getDepthImageView();
      depthAttachment.clearValue                = {.depthStencil = DEFAULT_VkClearDepthStencilValue};

      //RenderInfo
      VkRenderingInfo renderingInfo = DEFAULT_VkRenderingInfo;
      renderingInfo.renderArea      = DEFAULT_VkRect2D(m_gBuffers.getSize());
      renderingInfo.colorAttachmentCount = 1;
      renderingInfo.pColorAttachments    = &colorAttachment;
      renderingInfo.pDepthAttachment     = &depthAttachment;

      //Prepare the gbuffer for rendering
      nvvk::cmdImageMemoryBarrier(cmd, {m_gBuffers.getColorImage(eImgRendered), VK_IMAGE_LAYOUT_GENERAL,
                                        VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL});

      //We need to make the textures available to the graphics pipeline by binding the descriptor set to it
      //Bind info
      const VkBindDescriptorSetsInfo bindDescriptorSetsInfo{.sType      = VK_STRUCTURE_TYPE_BIND_DESCRIPTOR_SETS_INFO,
                                                            .stageFlags = VK_SHADER_STAGE_ALL_GRAPHICS,
                                                            .layout     = m_graphicPipelineLayout,
                                                            .firstSet   = 0,
                                                            .descriptorSetCount = 1,
                                                            .pDescriptorSets    = m_descrPack.getSetPtr()};

      //Bind the descriptor sets to the graphics pipeline
      vkCmdBindDescriptorSets2(cmd, &bindDescriptorSetsInfo);

      //Now begin render
      vkCmdBeginRendering(cmd, &renderingInfo);

      //dynamic rendering set up
      m_dynamicPipeline.rasterizationState.cullMode = VK_CULL_MODE_NONE;
      m_dynamicPipeline.cmdApplyAllStates(cmd);
      m_dynamicPipeline.cmdSetViewportAndScissor(cmd, m_app->getViewportSize());
      vkCmdSetDepthTestEnable(cmd, VK_TRUE);

      //bind the shaders
      m_dynamicPipeline.cmdBindShaders(cmd, {.vertex = m_vertexShader, .fragment = m_fragmentShader});

      //Get the vertex attrib in the shaders
      VkVertexInputBindingDescription2EXT bindingDescription = {};
      VkVertexInputAttributeDescription2EXT attributeDescription = {};
      vkCmdSetVertexInputEXT(cmd, 0, nullptr, 0, nullptr);

      for(size_t i = 0; i < m_sceneResource.instances.size(); i++)
      {
        uint32_t meshIndex = m_sceneResource.instances[i].meshIndex;
        const shaderio::GltfMesh& gltfMesh = m_sceneResource.meshes[meshIndex];
        const shaderio::TriangleMesh& triangleMesh = gltfMesh.triMesh;

        //The information that the sahders need is passed at each draw call through push constants
        pushVal.normalMatrix = glm::transpose(glm::inverse(glm::mat3(m_sceneResource.instances[i].transform)));
        pushVal.instanceIndex = int(i);
        vkCmdPushConstants2(cmd, &pushInfo);

        //get the buffer directly with pre-computed mapping
        uint32_t bufferIndex = m_sceneResource.meshToBufferIndex[meshIndex];
        const nvvk::Buffer& v           = m_sceneResource.bGltfDatas[bufferIndex];

        //Bind index buffers
        vkCmdBindIndexBuffer(cmd, v.buffer, triangleMesh.indices.offset, VkIndexType(gltfMesh.indexType));

        //Draw the mesh
        vkCmdDrawIndexed(cmd, triangleMesh.indices.count, 1, 0, 0, 0);
      
      }

      //Rendering iz done, yo
      vkCmdEndRendering(cmd);
      nvvk::cmdImageMemoryBarrier(cmd, {m_gBuffers.getColorImage(eImgRendered),
                                        VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL});
  }

  void onLastHeadlessFrame() override
  {
    m_app->saveImageToFile(m_gBuffers.getColorImage(eImgTonemapped), m_gBuffers.getSize(),
                           nvutils::getExecutablePath().replace_extension(".jpg").string());
  }

  std::shared_ptr<nvutils::CameraManipulator> getCameraManipulator() const { return m_cameraManip; }

  void postProcess(VkCommandBuffer cmd) { 
      NVVK_DBG_SCOPE(cmd);

      //default post-processing
      m_toneMapper.runCompute(cmd, m_gBuffers.getSize(), m_toneMapperData, m_gBuffers.getDescriptorImageInfo(eImgRendered),
                              m_gBuffers.getDescriptorImageInfo(eImgTonemapped));

      //Barrier to make sure the image is ready for display
      nvvk::cmdMemoryBarrier(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT);
 
  }
  void createScene()
  {
    SCOPED_TIMER(__FUNCTION__);
    //*Everytime we need want to do anything we issue a command to do it
    //To issue a command we need a command buffer, which basically include the instructions for that command

    VkCommandBuffer cmd = m_app->createTempCmdBuffer();

    //load the glTF resources
    //TODO: glTF models importing
    {
      tinygltf::Model teapotModel =
          nvsamples::loadGltfResources(nvutils::findFile("teapot.gltf", nvsamples::getResourcesDirs()));

      tinygltf::Model plane = nvsamples::loadGltfResources(nvutils::findFile("plane.gltf", nvsamples::getResourcesDirs()));


      //load the textures
      //TODO: texture loading
      {
        std::filesystem::path imageFilename = nvutils::findFile("tiled_floor.png", nvsamples::getResourcesDirs());
        //Create a texture from the image file
        //Image in Vulkan and typical image is two different things btw
        nvvk::Image texture = nvsamples::loadAndCreateImage(cmd, m_stagingUploader, m_app->getDevice(), imageFilename);
        NVVK_DBG_NAME(texture.image);                              //check if the image is loaded correctly
        m_samplerPool.acquireSampler(texture.descriptor.sampler);  //get the sampler of the texture
        m_textures.emplace_back(texture);                          //store the texture
      }

      //Upload the resources to the GPU
      //TODO: Dynamically load resources to the GPU
      {
        nvsamples::importGltfData(m_sceneResource, teapotModel, m_stagingUploader);
        nvsamples::importGltfData(m_sceneResource, plane, m_stagingUploader);
      }
    }
    //TODO: read the materials dynamically
    m_sceneResource.materials = {
        //for the teapot
        {.baseColorFactor = glm::vec4(0.8f, 1.0f, 0.6f, 1.0f), .metallicFactor = 0.5, .roughnessFactor = 0.5},
        //for the plane
        {.baseColorFactor = glm::vec4(1.0f, 1.0f, 1.0f, 1.0f), .metallicFactor = 0.1f, .roughnessFactor = 0.8f, .baseColorTextureIndex = 0}};

    //TODO: add instancing
    m_sceneResource.instances = {
        //for the tea pot
        {.transform     = glm::translate(glm::mat4(1), glm::vec3(0, 0, 0)) * glm::scale(glm::mat4(1), glm::vec3(0.5f)),
         .materialIndex = 0,
         .meshIndex     = 0},
        {.transform = glm::scale(glm::translate(glm::mat4(1), glm::vec3(0, -0.9f, 0)), glm::vec3(2.f)), .materialIndex = 1, .meshIndex = 1},
    };

    //Create our scene
    nvsamples::createGltfSceneInfoBuffer(m_sceneResource, m_stagingUploader);

    m_stagingUploader.cmdUploadAppended(cmd);

    //SceneCreateInfo
    shaderio::GltfSceneInfo& sceneInfo = m_sceneResource.sceneInfo;
    sceneInfo.useSky                   = false;                                         //use light
    sceneInfo.instances = (shaderio::GltfInstance*)m_sceneResource.bInstances.address;  //Address of the instance buffer
    sceneInfo.meshes    = (shaderio::GltfMesh*)m_sceneResource.bMeshes.address;         //addtess of the mesh buffer
    sceneInfo.materials = (shaderio::GltfMetallicRoughness*)m_sceneResource.bMaterials.address;  //address of the materials buffer
    sceneInfo.backgroundColor = {0.85f, 0.85f, 0.85f};                                           //offwhite color
    //initialise the default light
    sceneInfo.numLights                   = 1;
    sceneInfo.punctualLights[0].color     = glm::vec3(1.0f, 1.0f, 1.0f);
    sceneInfo.punctualLights[0].intensity = 4.0f;
    sceneInfo.punctualLights[0].position  = glm::vec3(1.0f, 1.0f, 1.0f);
    sceneInfo.punctualLights[0].direction = glm::vec3(1.0f, 1.0f, 1.0f);
    sceneInfo.punctualLights[0].type      = shaderio::GltfLightType::ePoint;  //Point light
    sceneInfo.punctualLights[0].coneAngle = 0.9f;

    m_app->submitAndWaitTempCmdBuffer(cmd);
    //Submit the command buffer to upload all of our scene info and resources

    //Set some default camera data
    m_cameraManip->setClipPlanes({0.01F, 100.0F});
    m_cameraManip->setLookat({0.0F, 0.5F, 5.0}, {0.F, 0.F, 0.F}, {0.0F, 1.0F, 0.0F});
  }

  //Descriptor sets manage resources that we send to the shaders
  //This includes vertices, indices, uv texture coordinates, light sources, light directions
  void createGraphicsDescriptorSetLayout() { 
      
      nvvk::DescriptorBindings bindings;
    
      bindings.addBinding({
        .binding = shaderio::BindingPoints::eTextures,
        .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
        .descriptorCount = 10,
        .stageFlags = VK_SHADER_STAGE_ALL},       
        VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT | VK_DESCRIPTOR_BINDING_UPDATE_UNUSED_WHILE_PENDING_BIT                      
        | VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT);
      m_descrPack.init(bindings, m_app->getDevice(), 1, VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT,
                       VK_DESCRIPTOR_POOL_CREATE_UPDATE_AFTER_BIND_BIT | VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT);
    
      NVVK_DBG_NAME(m_descrPack.getLayout());
      NVVK_DBG_NAME(m_descrPack.getPool());
      NVVK_DBG_NAME(m_descrPack.getSet(0));
  }

  //graphics pipeline to render the scene.
  //This will take care of the vertex shader, fragment shader, rasteri
  void createGraphicsPipelineLayout() {
      //Pushconstants pass the data to the shader at each frame
    const VkPushConstantRange pushConstantRange{
        .stageFlags = VK_SHADER_STAGE_ALL_GRAPHICS, 
        .offset = 0, 
        .size = sizeof(shaderio::TutoPushConstant)};

    const VkPipelineLayoutCreateInfo pipelineLayoutInfo{
        .sType                  = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount         = 1,
        .pSetLayouts            = m_descrPack.getLayoutPtr(),
        .pushConstantRangeCount = 1,
        .pPushConstantRanges    = &pushConstantRange,
    };

    NVVK_CHECK(vkCreatePipelineLayout(m_app->getDevice(), &pipelineLayoutInfo, nullptr, &m_graphicPipelineLayout));
    NVVK_DBG_NAME(m_graphicPipelineLayout);
  }

  //update the texture, textures are in the descriptor set (0)

  void updateTextures()
  {
    if(m_textures.empty())
      return;

    //update the descriptor set with the textures
    nvvk::WriteSetContainer write{};
    VkWriteDescriptorSet    allTextures =
        m_descrPack.makeWrite(shaderio::BindingPoints::eTextures, 0, 1, uint32_t(m_textures.size()));

    nvvk::Image* allImages = m_textures.data();
    write.append(allTextures, allImages);
    vkUpdateDescriptorSets(m_app->getDevice(), write.size(), write.data(), 0, nullptr);
  }

  //Shader compilation
  VkShaderModuleCreateInfo compileSlangShader(const std::filesystem::path filename, const std::span<const uint32_t>& spirv)
  {
    SCOPED_TIMER(__FUNCTION__);

    //default to pre-compiled shaders
    VkShaderModuleCreateInfo shaderCode = nvsamples::getShaderModuleCreateInfo(spirv);

    //try to compile shader
    std::filesystem::path shaderSource = nvutils::findFile(filename, nvsamples::getShaderDirs());

    if(m_slangCompiler.compileFile(shaderSource))
    {

       //Replace the default shaders with the compiled shaders
      shaderCode.codeSize = m_slangCompiler.getSpirvSize();
      shaderCode.pCode    = m_slangCompiler.getSpirv();
    }
    else
    {
      LOGE("Error compiling shaders: %s\n%s\n ", shaderSource.string().c_str(),
           m_slangCompiler.getLastDiagnosticMessage().c_str());
    }
    return shaderCode;
  }

  void compileAndCreateGraphicsShaders() { 
      SCOPED_TIMER(__FUNCTION__);

      //default shaders
      VkShaderModuleCreateInfo shaderCode = compileSlangShader("foundation.slang",foundation_slang);

      //Destroy the previous shaders if they exist
      vkDestroyShaderEXT(m_app->getDevice(), m_vertexShader, nullptr);
      vkDestroyShaderEXT(m_app->getDevice(), m_fragmentShader, nullptr);

      const VkPushConstantRange pushConstantRange{
          .stageFlags = VK_SHADER_STAGE_ALL_GRAPHICS, .offset = 0, .size = sizeof(shaderio::TutoPushConstant)
      };

      //shaderCreateInfo to create shader modules
      VkShaderCreateInfoEXT shaderCreateInfo{.sType                  = VK_STRUCTURE_TYPE_SHADER_CREATE_INFO_EXT,
                                             .codeType               = VK_SHADER_CODE_TYPE_SPIRV_EXT,
                                             .pName                  = "main",
                                             .setLayoutCount         = 1,
                                             .pSetLayouts            = m_descrPack.getLayoutPtr(),
                                             .pushConstantRangeCount = 1,
                                             .pPushConstantRanges    = &pushConstantRange};
      //Now we set up our shaders
      //vertex shader
      shaderCreateInfo.stage = VK_SHADER_STAGE_VERTEX_BIT;
      shaderCreateInfo.nextStage = VK_SHADER_STAGE_FRAGMENT_BIT;
      shaderCreateInfo.pName     = "vertexMain";
      shaderCreateInfo.codeSize  = shaderCode.codeSize;
      shaderCreateInfo.pCode     = shaderCode.pCode;
      
      vkCreateShadersEXT(m_app->getDevice(), 1U, &shaderCreateInfo, nullptr, &m_vertexShader);
      NVVK_DBG_NAME(m_vertexShader);

      shaderCreateInfo.stage     = VK_SHADER_STAGE_FRAGMENT_BIT;
      shaderCreateInfo.nextStage = 0;
      shaderCreateInfo.pName     = "fragmentMain";
      shaderCreateInfo.codeSize  = shaderCode.codeSize;
      shaderCreateInfo.pCode     = shaderCode.pCode;

      vkCreateShadersEXT(m_app->getDevice(), 1U, &shaderCreateInfo, nullptr, &m_fragmentShader);
      NVVK_DBG_NAME(m_fragmentShader);

  }

  void updateSceneBuffer(VkCommandBuffer cmd) {
    //update all of our UBO (the scene information stored as Unifor Buffer Object)
    NVVK_DBG_SCOPE(cmd);
      
    //Camera resources
    const glm::mat4& viewMatrix = m_cameraManip->getViewMatrix();
    const glm::mat4& projMatrix = m_cameraManip->getPerspectiveMatrix();

    //Scene resources
    m_sceneResource.sceneInfo.viewProjMatrix = projMatrix * viewMatrix;
    m_sceneResource.sceneInfo.cameraPosition = m_cameraManip->getEye();//get the camera position
    m_sceneResource.sceneInfo.instances      = (shaderio::GltfInstance*)m_sceneResource.bInstances.address;
    m_sceneResource.sceneInfo.meshes = (shaderio::GltfMesh*)m_sceneResource.bMeshes.address;  //address of the mesh buffer
    m_sceneResource.sceneInfo.materials = (shaderio::GltfMetallicRoughness*)m_sceneResource.bMaterials.address;  //address of the materials buffer

    //Update the scene buffer
    nvvk::cmdBufferMemoryBarrier(cmd, {m_sceneResource.bSceneInfo.buffer, VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
                                       VK_PIPELINE_STAGE_2_TRANSFER_BIT});
    vkCmdUpdateBuffer(cmd, m_sceneResource.bSceneInfo.buffer, 0, sizeof(shaderio::GltfSceneInfo), &m_sceneResource.sceneInfo);
    //switch the bits back with each other
    nvvk::cmdBufferMemoryBarrier(cmd, {m_sceneResource.bSceneInfo.buffer, VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                                       VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT});
  }

private:
  nvapp::Application*     m_app{};
  nvvk::ResourceAllocator m_allocator{};
  nvvk::StagingUploader   m_stagingUploader{};
  nvslang::SlangCompiler  m_slangCompiler{};
  nvvk::SamplerPool       m_samplerPool{};
  nvvk::GBuffer           m_gBuffers{};

  //default shaders
  nvshaders::SkySimple  m_skySimpleShader{};
  nvshaders::Tonemapper m_toneMapper{};
  shaderio::TonemapperData m_toneMapperData{};

  //override metallica roughness factor
  glm::vec2 m_metallicRoughnessOverride{-0.01f, -0.01f};

  //texture
  std::vector<nvvk::Image> m_textures{};  //basically an array of texture for us to sample

  //Scene resources
  nvsamples::GltfSceneResource m_sceneResource{};

  //cameras
  std::shared_ptr<nvutils::CameraManipulator> m_cameraManip{std::make_shared<nvutils::CameraManipulator>()};

  //descriptor pack
  nvvk::DescriptorPack m_descrPack;

  //graphics pipeline layout & pipeline
  VkPipelineLayout m_graphicPipelineLayout{};
  nvvk::GraphicsPipelineState m_dynamicPipeline{};

  //shaders
  VkShaderEXT m_vertexShader{};
  VkShaderEXT m_fragmentShader{};
};

//Main 
int main(int argc, char** argv) {
  nvapp::ApplicationCreateInfo appInfo{};

  //Parsing the command line
  nvutils::ParameterParser cli(nvutils::getExecutablePath().stem().string());
  nvutils::ParameterRegistry reg;
  reg.add({"headless", "Run in headless mode"}, &appInfo.headless, true);
  cli.add(reg);
  cli.parse(argc, argv);

  //AppInfo
  VkPhysicalDeviceShaderObjectFeaturesEXT shaderObjectFeatures{.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_OBJECT_FEATURES_EXT};
    
  nvvk::ContextInitInfo vkSetup{
      .instanceExtensions = {VK_EXT_DEBUG_UTILS_EXTENSION_NAME},
      .deviceExtensions =
          {
              {VK_KHR_PUSH_DESCRIPTOR_EXTENSION_NAME},
              {VK_EXT_SHADER_OBJECT_EXTENSION_NAME, &shaderObjectFeatures},
          },
  };

  if (!appInfo.headless)
  {
    nvvk::addSurfaceExtensions(vkSetup.instanceExtensions, &vkSetup.deviceExtensions);
  }

  //Validation layers
  nvvk::ValidationSettings validationSettings;
  validationSettings.setPreset(nvvk::ValidationSettings::LayerPresets::eStandard);
  vkSetup.instanceCreateInfoExt = validationSettings.buildPNextChain();

  //NSIGHT_AFTERMATH settings
#if defined(USE_NSIGHT_AFTERMATH)
  auto& aftermath = AftermathCrashTracker::getInstance();
  aftermath.initialize();
  aftermath.addExtensions(vkSetup.deviceExtensions);
  nvvk::checkError::getInstance().setCallbackFuntion([&](VkResult result) { aftermath.errorCallback(result); });  
#endif

  //Vulkan context init
  nvvk::Context vkContext;
  if(vkContext.init(vkSetup) != VK_SUCCESS)
  {
      LOGE("Error in VkContext creation\n");
      return 1;
  }

  //Set up the applicatopn
  appInfo.name = "Raster";
  appInfo.instance = vkContext.getInstance();
  appInfo.device   = vkContext.getDevice();
  appInfo.physicalDevice = vkContext.getPhysicalDevice();
  appInfo.queues         = vkContext.getQueueInfos();

  //create the application
  nvapp::Application application;
  application.init(appInfo);

  //Initialize elements to our app
  auto rasterizer = std::make_shared<raster>();
  auto elemCamera = std::make_shared<nvapp::ElementCamera>();
  auto windowTitle = std::make_shared<nvapp::ElementDefaultWindowTitle>();
  auto windowMenu  = std::make_shared<nvapp::ElementDefaultMenu>();
  auto camManip    = rasterizer->getCameraManipulator();
  elemCamera->setCameraManipulator(camManip);

  //Add all of them to it
  application.addElement(windowMenu);
  application.addElement(windowTitle);
  application.addElement(elemCamera);
  application.addElement(rasterizer);

  application.run();
  application.deinit();
  vkContext.deinit();

  return 0;


}



