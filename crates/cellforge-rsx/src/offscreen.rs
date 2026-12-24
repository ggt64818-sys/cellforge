//! Headless offscreen Vulkan renderer for capturing `HwFrame` draws to RGBA8 without a window.

use std::collections::HashMap;
use std::ffi::CString;
use std::ptr;

use ash::vk;

use crate::vulkan::{VulkanError, VulkanRenderer};
use crate::{spirv, GpuTopology, HwBlendMode, HwDrawKind, HwFrame, HwTexKey, PresentedFrame};

struct OffscreenTex {
    image: vk::Image,
    memory: vk::DeviceMemory,
    view: vk::ImageView,
    desc_set: vk::DescriptorSet,
}

pub struct OffscreenVulkanRenderer {
    _entry: ash::Entry,
    instance: ash::Instance,
    physical_device: vk::PhysicalDevice,
    device: ash::Device,
    queue: vk::Queue,
    command_pool: vk::CommandPool,
    command_buffer: vk::CommandBuffer,
    width: u32,
    height: u32,
    color_image: vk::Image,
    color_mem: vk::DeviceMemory,
    color_view: vk::ImageView,
    depth_image: vk::Image,
    depth_mem: vk::DeviceMemory,
    depth_view: vk::ImageView,
    render_pass: vk::RenderPass,
    framebuffer: vk::Framebuffer,
    descriptor_set_layout: vk::DescriptorSetLayout,
    descriptor_pool: vk::DescriptorPool,
    sampler_repeat: vk::Sampler,
    sampler_clamp: vk::Sampler,
    hw_pipeline_layout: vk::PipelineLayout,
    pipeline_opaque: vk::Pipeline,
    pipeline_alpha: vk::Pipeline,
    pipeline_additive: vk::Pipeline,
    gpu_vp_dsl: vk::DescriptorSetLayout,
    gpu_vp_ds: vk::DescriptorSet,
    gpu_vp_pipeline_layout: vk::PipelineLayout,
    gpu_vp_frag_module: vk::ShaderModule,
    gpu_vp_shaders: HashMap<u64, Vec<u32>>,
    gpu_vp_pipelines: HashMap<(u64, HwBlendMode, GpuTopology, bool, bool, u32), vk::Pipeline>,
    textures: HashMap<HwTexKey, OffscreenTex>,
    white_tex: OffscreenTex,
    hw_vb: Option<(vk::Buffer, vk::DeviceMemory, *mut u8, usize)>,
    gpu_consts_buf: Option<(vk::Buffer, vk::DeviceMemory, *mut u8, usize)>,
    gpu_data_buf: Option<(vk::Buffer, vk::DeviceMemory, *mut u8, usize)>,
    gpu_uniforms_buf: Option<(vk::Buffer, vk::DeviceMemory, *mut u8, usize)>,
    gpu_index_buf: Option<(vk::Buffer, vk::DeviceMemory, *mut u8, usize)>,
}

impl OffscreenVulkanRenderer {
    pub fn new(width: u32, height: u32) -> Result<Self, VulkanError> {
        let width = width.max(1);
        let height = height.max(1);
        unsafe {
            let entry = ash::Entry::load()?;
            let app_name = CString::new("CellForge-Headless").unwrap();
            let app_info = vk::ApplicationInfo::default()
                .application_name(&app_name)
                .api_version(vk::make_api_version(0, 1, 2, 0));
            let instance =
                entry.create_instance(&vk::InstanceCreateInfo::default().application_info(&app_info), None)?;

            let pdevs = instance.enumerate_physical_devices()?;
            let mut chosen: Option<(vk::PhysicalDevice, u32, bool)> = None;
            for pdev in pdevs {
                let props = instance.get_physical_device_properties(pdev);
                let qprops = instance.get_physical_device_queue_family_properties(pdev);
                if let Some((idx, _)) = qprops
                    .iter()
                    .enumerate()
                    .find(|(_, qp)| qp.queue_flags.contains(vk::QueueFlags::GRAPHICS))
                {
                    let is_discrete = props.device_type == vk::PhysicalDeviceType::DISCRETE_GPU;
                    if chosen.is_none() || (is_discrete && !chosen.unwrap().2) {
                        chosen = Some((pdev, idx as u32, is_discrete));
                    }
                }
            }
            let (physical_device, q_idx, _) = chosen.ok_or(VulkanError::NoSuitableGpu)?;
            let prios = [1.0f32];
            let q_infos = [vk::DeviceQueueCreateInfo::default()
                .queue_family_index(q_idx)
                .queue_priorities(&prios)];
            let device = instance.create_device(
                physical_device,
                &vk::DeviceCreateInfo::default().queue_create_infos(&q_infos),
                None,
            )?;
            let queue = device.get_device_queue(q_idx, 0);

            let command_pool = device.create_command_pool(
                &vk::CommandPoolCreateInfo::default()
                    .queue_family_index(q_idx)
                    .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                None,
            )?;
            let command_buffer = device.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(command_pool)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(1),
            )?[0];

            // Color attachment (R8G8B8A8_UNORM, TRANSFER_SRC for readback)
            let color_image = device.create_image(
                &vk::ImageCreateInfo::default()
                    .image_type(vk::ImageType::TYPE_2D)
                    .format(vk::Format::R8G8B8A8_UNORM)
                    .extent(vk::Extent3D { width, height, depth: 1 })
                    .mip_levels(1)
                    .array_layers(1)
                    .samples(vk::SampleCountFlags::TYPE_1)
                    .tiling(vk::ImageTiling::OPTIMAL)
                    .usage(vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC)
                    .initial_layout(vk::ImageLayout::UNDEFINED),
                None,
            )?;
            let c_req = device.get_image_memory_requirements(color_image);
            let c_mt = VulkanRenderer::find_memory_type(
                &instance,
                physical_device,
                c_req.memory_type_bits,
                vk::MemoryPropertyFlags::DEVICE_LOCAL,
            )?;
            let color_mem = device.allocate_memory(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(c_req.size)
                    .memory_type_index(c_mt),
                None,
            )?;
            device.bind_image_memory(color_image, color_mem, 0)?;
            let color_view = device.create_image_view(
                &vk::ImageViewCreateInfo::default()
                    .image(color_image)
                    .view_type(vk::ImageViewType::TYPE_2D)
                    .format(vk::Format::R8G8B8A8_UNORM)
                    .subresource_range(vk::ImageSubresourceRange {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        base_mip_level: 0,
                        level_count: 1,
                        base_array_layer: 0,
                        layer_count: 1,
                    }),
                None,
            )?;

            let extent = vk::Extent2D { width, height };
            let (depth_image, depth_mem, depth_view) =
                VulkanRenderer::create_depth_resources(&instance, physical_device, &device, extent)?;

            let attachments = [
                vk::AttachmentDescription::default()
                    .format(vk::Format::R8G8B8A8_UNORM)
                    .samples(vk::SampleCountFlags::TYPE_1)
                    .load_op(vk::AttachmentLoadOp::CLEAR)
                    .store_op(vk::AttachmentStoreOp::STORE)
                    .initial_layout(vk::ImageLayout::UNDEFINED)
                    .final_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL),
                vk::AttachmentDescription::default()
                    .format(vk::Format::D32_SFLOAT)
                    .samples(vk::SampleCountFlags::TYPE_1)
                    .load_op(vk::AttachmentLoadOp::CLEAR)
                    .store_op(vk::AttachmentStoreOp::DONT_CARE)
                    .stencil_load_op(vk::AttachmentLoadOp::DONT_CARE)
                    .stencil_store_op(vk::AttachmentStoreOp::DONT_CARE)
                    .initial_layout(vk::ImageLayout::UNDEFINED)
                    .final_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL),
            ];
            let color_ref = [vk::AttachmentReference {
                attachment: 0,
                layout: vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
            }];
            let depth_ref = vk::AttachmentReference {
                attachment: 1,
                layout: vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
            };
            let subpass = [vk::SubpassDescription::default()
                .pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS)
                .color_attachments(&color_ref)
                .depth_stencil_attachment(&depth_ref)];
            let render_pass = device.create_render_pass(
                &vk::RenderPassCreateInfo::default()
                    .attachments(&attachments)
                    .subpasses(&subpass),
                None,
            )?;
            let fb_att = [color_view, depth_view];
            let framebuffer = device.create_framebuffer(
                &vk::FramebufferCreateInfo::default()
                    .render_pass(render_pass)
                    .attachments(&fb_att)
                    .width(width)
                    .height(height)
                    .layers(1),
                None,
            )?;

            let img_binding = [vk::DescriptorSetLayoutBinding::default()
                .binding(0)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::FRAGMENT)];
            let descriptor_set_layout = device.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&img_binding),
                None,
            )?;
            let ssbo_bindings = [
                vk::DescriptorSetLayoutBinding::default()
                    .binding(0)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::VERTEX),
                vk::DescriptorSetLayoutBinding::default()
                    .binding(1)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::VERTEX),
                vk::DescriptorSetLayoutBinding::default()
                    .binding(2)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::VERTEX),
            ];
            let gpu_vp_dsl = device.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&ssbo_bindings),
                None,
            )?;
            let pool_sizes = [
                vk::DescriptorPoolSize {
                    ty: vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
                    descriptor_count: 1024,
                },
                vk::DescriptorPoolSize {
                    ty: vk::DescriptorType::STORAGE_BUFFER,
                    descriptor_count: 16,
                },
            ];
            let descriptor_pool = device.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .max_sets(1030)
                    .pool_sizes(&pool_sizes),
                None,
            )?;
            let gpu_vp_ds = device.allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(descriptor_pool)
                    .set_layouts(&[gpu_vp_dsl]),
            )?[0];

            let sampler_repeat = device.create_sampler(
                &vk::SamplerCreateInfo::default()
                    .mag_filter(vk::Filter::LINEAR)
                    .min_filter(vk::Filter::LINEAR)
                    .address_mode_u(vk::SamplerAddressMode::REPEAT)
                    .address_mode_v(vk::SamplerAddressMode::REPEAT)
                    .address_mode_w(vk::SamplerAddressMode::REPEAT),
                None,
            )?;
            let sampler_clamp = device.create_sampler(
                &vk::SamplerCreateInfo::default()
                    .mag_filter(vk::Filter::LINEAR)
                    .min_filter(vk::Filter::LINEAR)
                    .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE),
                None,
            )?;

            let hw_set_layouts = [descriptor_set_layout, descriptor_set_layout];
            let hw_pipeline_layout = device.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default().set_layouts(&hw_set_layouts),
                None,
            )?;
            let pipeline_opaque =
                VulkanRenderer::create_rsx_hw_pipeline(&device, render_pass, hw_pipeline_layout, HwBlendMode::Opaque)?;
            let pipeline_alpha =
                VulkanRenderer::create_rsx_hw_pipeline(&device, render_pass, hw_pipeline_layout, HwBlendMode::Alpha)?;
            let pipeline_additive = VulkanRenderer::create_rsx_hw_pipeline(
                &device,
                render_pass,
                hw_pipeline_layout,
                HwBlendMode::Additive,
            )?;

            let gpu_vp_set_layouts = [descriptor_set_layout, descriptor_set_layout, gpu_vp_dsl];
            let push_ranges = [vk::PushConstantRange {
                stage_flags: vk::ShaderStageFlags::VERTEX,
                offset: 0,
                size: 4,
            }];
            let gpu_vp_pipeline_layout = device.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(&gpu_vp_set_layouts)
                    .push_constant_ranges(&push_ranges),
                None,
            )?;
            let frag_spv = spirv::build_rsx_hw_frag_spv();
            let gpu_vp_frag_module = device.create_shader_module(
                &vk::ShaderModuleCreateInfo::default().code(&frag_spv),
                None,
            )?;

            let white_tex = Self::create_and_upload_tex(
                &instance,
                physical_device,
                &device,
                queue,
                command_pool,
                descriptor_pool,
                descriptor_set_layout,
                sampler_clamp,
                1,
                1,
                &[255, 255, 255, 255],
            )?;

            Ok(Self {
                _entry: entry,
                instance,
                physical_device,
                device,
                queue,
                command_pool,
                command_buffer,
                width,
                height,
                color_image,
                color_mem,
                color_view,
                depth_image,
                depth_mem,
                depth_view,
                render_pass,
                framebuffer,
                descriptor_set_layout,
                descriptor_pool,
                sampler_repeat,
                sampler_clamp,
                hw_pipeline_layout,
                pipeline_opaque,
                pipeline_alpha,
                pipeline_additive,
                gpu_vp_dsl,
                gpu_vp_ds,
                gpu_vp_pipeline_layout,
                gpu_vp_frag_module,
                gpu_vp_shaders: HashMap::new(),
                gpu_vp_pipelines: HashMap::new(),
                textures: HashMap::new(),
                white_tex,
                hw_vb: None,
                gpu_consts_buf: None,
                gpu_data_buf: None,
                gpu_uniforms_buf: None,
                gpu_index_buf: None,
            })
        }
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn create_and_upload_tex(
        instance: &ash::Instance,
        physical_device: vk::PhysicalDevice,
        device: &ash::Device,
        queue: vk::Queue,
        command_pool: vk::CommandPool,
        descriptor_pool: vk::DescriptorPool,
        dsl: vk::DescriptorSetLayout,
        sampler: vk::Sampler,
        w: u32,
        h: u32,
        rgba: &[u8],
    ) -> Result<OffscreenTex, VulkanError> {
        let image = device.create_image(
            &vk::ImageCreateInfo::default()
                .image_type(vk::ImageType::TYPE_2D)
                .format(vk::Format::R8G8B8A8_UNORM)
                .extent(vk::Extent3D { width: w.max(1), height: h.max(1), depth: 1 })
                .mip_levels(1)
                .array_layers(1)
                .samples(vk::SampleCountFlags::TYPE_1)
                .tiling(vk::ImageTiling::OPTIMAL)
                .usage(vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::SAMPLED)
                .initial_layout(vk::ImageLayout::UNDEFINED),
            None,
        )?;
        let req = device.get_image_memory_requirements(image);
        let mt = VulkanRenderer::find_memory_type(
            instance,
            physical_device,
            req.memory_type_bits,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
        )?;
        let memory = device.allocate_memory(
            &vk::MemoryAllocateInfo::default()
                .allocation_size(req.size)
                .memory_type_index(mt),
            None,
        )?;
        device.bind_image_memory(image, memory, 0)?;
        let view = device.create_image_view(
            &vk::ImageViewCreateInfo::default()
                .image(image)
                .view_type(vk::ImageViewType::TYPE_2D)
                .format(vk::Format::R8G8B8A8_UNORM)
                .subresource_range(vk::ImageSubresourceRange {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    base_mip_level: 0,
                    level_count: 1,
                    base_array_layer: 0,
                    layer_count: 1,
                }),
            None,
        )?;
        let desc_set = device.allocate_descriptor_sets(
            &vk::DescriptorSetAllocateInfo::default()
                .descriptor_pool(descriptor_pool)
                .set_layouts(&[dsl]),
        )?[0];
        let img_info = [vk::DescriptorImageInfo::default()
            .sampler(sampler)
            .image_view(view)
            .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)];
        device.update_descriptor_sets(
            &[vk::WriteDescriptorSet::default()
                .dst_set(desc_set)
                .dst_binding(0)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .image_info(&img_info)],
            &[],
        );

        let (staging, staging_mem) = VulkanRenderer::create_host_buffer(
            instance,
            physical_device,
            device,
            rgba,
            vk::BufferUsageFlags::TRANSFER_SRC,
        )?;
        let cb = device.allocate_command_buffers(
            &vk::CommandBufferAllocateInfo::default()
                .command_pool(command_pool)
                .level(vk::CommandBufferLevel::PRIMARY)
                .command_buffer_count(1),
        )?[0];
        device.begin_command_buffer(
            cb,
            &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
        )?;
        let to_dst = vk::ImageMemoryBarrier::default()
            .old_layout(vk::ImageLayout::UNDEFINED)
            .new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
            .image(image)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: 0,
                layer_count: 1,
            })
            .dst_access_mask(vk::AccessFlags::TRANSFER_WRITE);
        device.cmd_pipeline_barrier(
            cb,
            vk::PipelineStageFlags::TOP_OF_PIPE,
            vk::PipelineStageFlags::TRANSFER,
            vk::DependencyFlags::empty(),
            &[],
            &[],
            &[to_dst],
        );
        let region = vk::BufferImageCopy::default()
            .image_subresource(vk::ImageSubresourceLayers {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                mip_level: 0,
                base_array_layer: 0,
                layer_count: 1,
            })
            .image_extent(vk::Extent3D { width: w.max(1), height: h.max(1), depth: 1 });
        device.cmd_copy_buffer_to_image(cb, staging, image, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &[region]);
        let to_read = vk::ImageMemoryBarrier::default()
            .old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
            .new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
            .image(image)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: 0,
                layer_count: 1,
            })
            .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
            .dst_access_mask(vk::AccessFlags::SHADER_READ);
        device.cmd_pipeline_barrier(
            cb,
            vk::PipelineStageFlags::TRANSFER,
            vk::PipelineStageFlags::FRAGMENT_SHADER,
            vk::DependencyFlags::empty(),
            &[],
            &[],
            &[to_read],
        );
        device.end_command_buffer(cb)?;
        device.queue_submit(queue, &[vk::SubmitInfo::default().command_buffers(&[cb])], vk::Fence::null())?;
        device.queue_wait_idle(queue)?;
        device.free_command_buffers(command_pool, &[cb]);
        device.destroy_buffer(staging, None);
        device.free_memory(staging_mem, None);

        Ok(OffscreenTex { image, memory, view, desc_set })
    }

    /// Uploads newly-decoded textures and caches newly-compiled NV40 VP SPIR-V modules from `hw`.
    pub fn ingest_resources(&mut self, hw: &HwFrame) -> Result<(), VulkanError> {
        unsafe {
            for (key, rgba) in &hw.new_textures {
                if let Some(old) = self.textures.remove(key) {
                    self.device.destroy_image_view(old.view, None);
                    self.device.destroy_image(old.image, None);
                    self.device.free_memory(old.memory, None);
                }
                let sampler = if key.wrap_s == 3 || key.wrap_t == 3 {
                    self.sampler_clamp
                } else {
                    self.sampler_repeat
                };
                if let Ok(tex) = Self::create_and_upload_tex(
                    &self.instance,
                    self.physical_device,
                    &self.device,
                    self.queue,
                    self.command_pool,
                    self.descriptor_pool,
                    self.descriptor_set_layout,
                    sampler,
                    key.width,
                    key.height,
                    rgba,
                ) {
                    self.textures.insert(*key, tex);
                }
            }
            for (h, spv) in &hw.gpu_shaders {
                self.gpu_vp_shaders.entry(*h).or_insert_with(|| spv.to_vec());
            }
        }
        Ok(())
    }

    /// Renders `hw` to the offscreen attachment and reads back the RGBA8 image.
    pub fn render_to_rgba(&mut self, hw: &HwFrame) -> Result<PresentedFrame, VulkanError> {
        self.ingest_resources(hw)?;
        unsafe {
            if !hw.vertices.is_empty() {
                let bytes = std::slice::from_raw_parts(
                    hw.vertices.as_ptr().cast::<u8>(),
                    std::mem::size_of_val(hw.vertices.as_slice()),
                );
                VulkanRenderer::upload_mapped_buf(
                    &self.instance,
                    self.physical_device,
                    &self.device,
                    &mut self.hw_vb,
                    bytes,
                    vk::BufferUsageFlags::VERTEX_BUFFER,
                )?;
            }
            let has_gpu_vp = !hw.gpu_indices.is_empty() && !hw.gpu_uniforms.is_empty();
            if has_gpu_vp {
                let c_bytes = std::slice::from_raw_parts(
                    hw.gpu_consts.as_ptr().cast::<u8>(),
                    std::mem::size_of_val(hw.gpu_consts.as_slice()),
                );
                let d_bytes = std::slice::from_raw_parts(
                    hw.gpu_data.as_ptr().cast::<u8>(),
                    std::mem::size_of_val(hw.gpu_data.as_slice()),
                );
                let u_bytes = std::slice::from_raw_parts(
                    hw.gpu_uniforms.as_ptr().cast::<u8>(),
                    std::mem::size_of_val(hw.gpu_uniforms.as_slice()),
                );
                let i_bytes = std::slice::from_raw_parts(
                    hw.gpu_indices.as_ptr().cast::<u8>(),
                    std::mem::size_of_val(hw.gpu_indices.as_slice()),
                );
                let r0 = VulkanRenderer::upload_mapped_buf(&self.instance, self.physical_device, &self.device, &mut self.gpu_consts_buf, c_bytes, vk::BufferUsageFlags::STORAGE_BUFFER)?;
                let r1 = VulkanRenderer::upload_mapped_buf(&self.instance, self.physical_device, &self.device, &mut self.gpu_data_buf, d_bytes, vk::BufferUsageFlags::STORAGE_BUFFER)?;
                let r2 = VulkanRenderer::upload_mapped_buf(&self.instance, self.physical_device, &self.device, &mut self.gpu_uniforms_buf, u_bytes, vk::BufferUsageFlags::STORAGE_BUFFER)?;
                let _ = VulkanRenderer::upload_mapped_buf(&self.instance, self.physical_device, &self.device, &mut self.gpu_index_buf, i_bytes, vk::BufferUsageFlags::INDEX_BUFFER)?;
                if r0 || r1 || r2 {
                    let (b0, _, _, _) = self.gpu_consts_buf.unwrap();
                    let (b1, _, _, _) = self.gpu_data_buf.unwrap();
                    let (b2, _, _, _) = self.gpu_uniforms_buf.unwrap();
                    let bi0 = [vk::DescriptorBufferInfo::default().buffer(b0).range(vk::WHOLE_SIZE)];
                    let bi1 = [vk::DescriptorBufferInfo::default().buffer(b1).range(vk::WHOLE_SIZE)];
                    let bi2 = [vk::DescriptorBufferInfo::default().buffer(b2).range(vk::WHOLE_SIZE)];
                    self.device.update_descriptor_sets(
                        &[
                            vk::WriteDescriptorSet::default().dst_set(self.gpu_vp_ds).dst_binding(0).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(&bi0),
                            vk::WriteDescriptorSet::default().dst_set(self.gpu_vp_ds).dst_binding(1).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(&bi1),
                            vk::WriteDescriptorSet::default().dst_set(self.gpu_vp_ds).dst_binding(2).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(&bi2),
                        ],
                        &[],
                    );
                }
                for d in &hw.draws {
                    if let HwDrawKind::GpuVp { vp_hash, topology, .. } = d.kind {
                        let key = (vp_hash, d.blend, topology, d.depth_test, d.depth_write, d.depth_func);
                        if !self.gpu_vp_pipelines.contains_key(&key) {
                            if let Some(spv) = self.gpu_vp_shaders.get(&vp_hash) {
                                if let Ok(p) = VulkanRenderer::create_gpu_vp_pipeline(
                                    &self.device,
                                    self.render_pass,
                                    self.gpu_vp_pipeline_layout,
                                    spv,
                                    self.gpu_vp_frag_module,
                                    d.blend,
                                    topology,
                                    d.depth_test,
                                    d.depth_write,
                                    d.depth_func,
                                ) {
                                    self.gpu_vp_pipelines.insert(key, p);
                                }
                            }
                        }
                    }
                }
            }

            let cb = self.command_buffer;
            self.device.reset_command_buffer(cb, vk::CommandBufferResetFlags::empty())?;
            self.device.begin_command_buffer(
                cb,
                &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )?;
            let clear_values = [
                vk::ClearValue { color: vk::ClearColorValue { float32: hw.clear_color } },
                vk::ClearValue { depth_stencil: vk::ClearDepthStencilValue { depth: 1.0, stencil: 0 } },
            ];
            let render_area = vk::Rect2D {
                offset: vk::Offset2D { x: 0, y: 0 },
                extent: vk::Extent2D { width: self.width, height: self.height },
            };
            self.device.cmd_begin_render_pass(
                cb,
                &vk::RenderPassBeginInfo::default()
                    .render_pass(self.render_pass)
                    .framebuffer(self.framebuffer)
                    .render_area(render_area)
                    .clear_values(&clear_values),
                vk::SubpassContents::INLINE,
            );
            let vp = vk::Viewport {
                x: 0.0,
                y: 0.0,
                width: self.width as f32,
                height: self.height as f32,
                min_depth: 0.0,
                max_depth: 1.0,
            };
            self.device.cmd_set_viewport(cb, 0, &[vp]);
            for d in &hw.draws {
                let sc = if let Some([sx, sy, sw, sh]) = d.scissor {
                    vk::Rect2D {
                        offset: vk::Offset2D { x: sx as i32, y: sy as i32 },
                        extent: vk::Extent2D { width: sw.min(self.width), height: sh.min(self.height) },
                    }
                } else {
                    render_area
                };
                self.device.cmd_set_scissor(cb, 0, &[sc]);
                let ds0 = d.tex_key.and_then(|k| self.textures.get(&k)).map(|t| t.desc_set).unwrap_or(self.white_tex.desc_set);
                let ds1 = d.mask_tex_key.and_then(|k| self.textures.get(&k)).map(|t| t.desc_set).unwrap_or(self.white_tex.desc_set);
                match d.kind {
                    HwDrawKind::Cpu { first_vertex, vertex_count } => {
                        let Some((vb, _, _, _)) = self.hw_vb else { continue };
                        let pipe = match d.blend {
                            HwBlendMode::Opaque => self.pipeline_opaque,
                            HwBlendMode::Alpha => self.pipeline_alpha,
                            HwBlendMode::Additive => self.pipeline_additive,
                        };
                        self.device.cmd_bind_pipeline(cb, vk::PipelineBindPoint::GRAPHICS, pipe);
                        self.device.cmd_bind_descriptor_sets(cb, vk::PipelineBindPoint::GRAPHICS, self.hw_pipeline_layout, 0, &[ds0, ds1], &[]);
                        self.device.cmd_bind_vertex_buffers(cb, 0, &[vb], &[0]);
                        self.device.cmd_draw(cb, vertex_count, 1, first_vertex, 0);
                    }
                    HwDrawKind::GpuVp { vp_hash, draw_uniform_idx, first_index, index_count, topology } => {
                        let Some((ib, _, _, _)) = self.gpu_index_buf else { continue };
                        let Some(&pipe) = self.gpu_vp_pipelines.get(&(vp_hash, d.blend, topology, d.depth_test, d.depth_write, d.depth_func)) else { continue };
                        self.device.cmd_bind_pipeline(cb, vk::PipelineBindPoint::GRAPHICS, pipe);
                        self.device.cmd_bind_descriptor_sets(cb, vk::PipelineBindPoint::GRAPHICS, self.gpu_vp_pipeline_layout, 0, &[ds0, ds1, self.gpu_vp_ds], &[]);
                        self.device.cmd_push_constants(cb, self.gpu_vp_pipeline_layout, vk::ShaderStageFlags::VERTEX, 0, &draw_uniform_idx.to_ne_bytes());
                        self.device.cmd_bind_index_buffer(cb, ib, 0, vk::IndexType::UINT32);
                        self.device.cmd_draw_indexed(cb, index_count, 1, first_index, 0, 0);
                    }
                }
            }
            self.device.cmd_end_render_pass(cb);

            let byte_size = (self.width as u64) * (self.height as u64) * 4;
            let (read_buf, read_mem) = VulkanRenderer::create_host_buffer_uninit(
                &self.instance,
                self.physical_device,
                &self.device,
                byte_size,
                vk::BufferUsageFlags::TRANSFER_DST,
            )?;
            let copy = vk::BufferImageCopy::default()
                .image_subresource(vk::ImageSubresourceLayers {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    mip_level: 0,
                    base_array_layer: 0,
                    layer_count: 1,
                })
                .image_extent(vk::Extent3D { width: self.width, height: self.height, depth: 1 });
            self.device.cmd_copy_image_to_buffer(
                cb,
                self.color_image,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                read_buf,
                &[copy],
            );
            self.device.end_command_buffer(cb)?;
            self.device.queue_submit(self.queue, &[vk::SubmitInfo::default().command_buffers(&[cb])], vk::Fence::null())?;
            self.device.queue_wait_idle(self.queue)?;

            let mut rgba = vec![0u8; byte_size as usize];
            let mapped = self.device.map_memory(read_mem, 0, byte_size, vk::MemoryMapFlags::empty())? as *const u8;
            ptr::copy_nonoverlapping(mapped, rgba.as_mut_ptr(), byte_size as usize);
            self.device.unmap_memory(read_mem);
            self.device.destroy_buffer(read_buf, None);
            self.device.free_memory(read_mem, None);

            Ok(PresentedFrame { width: self.width, height: self.height, rgba, flip_count: 0, hw_frame: None })
        }
    }
}

impl Drop for OffscreenVulkanRenderer {
    fn drop(&mut self) {
        unsafe {
            let _ = self.device.device_wait_idle();
            for slot in [&mut self.hw_vb, &mut self.gpu_consts_buf, &mut self.gpu_data_buf, &mut self.gpu_uniforms_buf, &mut self.gpu_index_buf] {
                if let Some((b, m, _, _)) = slot.take() {
                    self.device.unmap_memory(m);
                    self.device.destroy_buffer(b, None);
                    self.device.free_memory(m, None);
                }
            }
            for (_, p) in self.gpu_vp_pipelines.drain() {
                self.device.destroy_pipeline(p, None);
            }
            self.device.destroy_shader_module(self.gpu_vp_frag_module, None);
            self.device.destroy_pipeline_layout(self.gpu_vp_pipeline_layout, None);
            self.device.destroy_pipeline(self.pipeline_opaque, None);
            self.device.destroy_pipeline(self.pipeline_alpha, None);
            self.device.destroy_pipeline(self.pipeline_additive, None);
            self.device.destroy_pipeline_layout(self.hw_pipeline_layout, None);
            for (_, t) in self.textures.drain() {
                self.device.destroy_image_view(t.view, None);
                self.device.destroy_image(t.image, None);
                self.device.free_memory(t.memory, None);
            }
            self.device.destroy_image_view(self.white_tex.view, None);
            self.device.destroy_image(self.white_tex.image, None);
            self.device.free_memory(self.white_tex.memory, None);
            self.device.destroy_sampler(self.sampler_repeat, None);
            self.device.destroy_sampler(self.sampler_clamp, None);
            self.device.destroy_descriptor_pool(self.descriptor_pool, None);
            self.device.destroy_descriptor_set_layout(self.gpu_vp_dsl, None);
            self.device.destroy_descriptor_set_layout(self.descriptor_set_layout, None);
            self.device.destroy_framebuffer(self.framebuffer, None);
            self.device.destroy_render_pass(self.render_pass, None);
            self.device.destroy_image_view(self.depth_view, None);
            self.device.destroy_image(self.depth_image, None);
            self.device.free_memory(self.depth_mem, None);
            self.device.destroy_image_view(self.color_view, None);
            self.device.destroy_image(self.color_image, None);
            self.device.free_memory(self.color_mem, None);
            self.device.destroy_command_pool(self.command_pool, None);
            self.device.destroy_device(None);
            self.instance.destroy_instance(None);
        }
    }
}
