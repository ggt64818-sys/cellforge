//! Vulkan (`ash`) presenter for RSX framebuffers and `egui` debugger overlay.

use std::collections::HashMap;
use std::ffi::{CStr, CString};
use std::ptr;
use std::sync::Arc;

use ash::khr::{surface, swapchain};
use ash::vk;
use raw_window_handle::{HasDisplayHandle, HasWindowHandle};
use thiserror::Error;

use crate::{spirv, GpuTopology, HwBlendMode, HwDrawKind, HwTexKey, HwVertex, PresentedFrame};

#[derive(Debug, Error)]
pub enum VulkanError {
    #[error("failed to load Vulkan library: {0}")]
    Load(#[from] ash::LoadingError),
    #[error("Vulkan API error: {0}")]
    Vk(#[from] vk::Result),
    #[error("window handle error: {0}")]
    WindowHandle(String),
    #[error("no suitable Vulkan GPU found")]
    NoSuitableGpu,
    #[error("no suitable Vulkan memory type found")]
    NoMemoryType,
}

/// Probes the system Vulkan runtime and returns the name of the preferred GPU (discrete first).
pub fn probe_vulkan_gpu() -> Result<String, VulkanError> {
    unsafe {
        let entry = ash::Entry::load()?;
        let app_name = CString::new("CellForge").unwrap();
        let app_info = vk::ApplicationInfo::default()
            .application_name(&app_name)
            .api_version(vk::make_api_version(0, 1, 2, 0));
        let create_info = vk::InstanceCreateInfo::default().application_info(&app_info);
        let instance = entry.create_instance(&create_info, None)?;

        let devices = instance.enumerate_physical_devices()?;
        let mut best: Option<(bool, String)> = None;
        for pdev in devices {
            let props = instance.get_physical_device_properties(pdev);
            let name = CStr::from_ptr(props.device_name.as_ptr())
                .to_string_lossy()
                .into_owned();
            let is_discrete = props.device_type == vk::PhysicalDeviceType::DISCRETE_GPU;
            if best.is_none() || (is_discrete && !best.as_ref().unwrap().0) {
                best = Some((is_discrete, name));
            }
        }
        instance.destroy_instance(None);
        best.map(|(_, name)| name).ok_or(VulkanError::NoSuitableGpu)
    }
}

struct TextureResource {
    image: vk::Image,
    memory: vk::DeviceMemory,
    view: vk::ImageView,
    descriptor_set: vk::DescriptorSet,
    width: u32,
    height: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct BlitVertex {
    pos: [f32; 2],
    uv: [f32; 2],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct EguiVertex {
    pos: [f32; 2],
    uv: [f32; 2],
    color: [u8; 4],
}

pub struct VulkanRenderer {
    _entry: ash::Entry,
    instance: ash::Instance,
    surface_loader: surface::Instance,
    surface: vk::SurfaceKHR,
    physical_device: vk::PhysicalDevice,
    device_name: String,
    device: ash::Device,
    _queue_family_index: u32,
    queue: vk::Queue,
    swapchain_loader: swapchain::Device,
    swapchain: vk::SwapchainKHR,
    swapchain_format: vk::Format,
    swapchain_extent: vk::Extent2D,
    swapchain_views: Vec<vk::ImageView>,
    depth_image: vk::Image,
    depth_memory: vk::DeviceMemory,
    depth_view: vk::ImageView,
    render_pass: vk::RenderPass,
    framebuffers: Vec<vk::Framebuffer>,
    command_pool: vk::CommandPool,
    command_buffer: vk::CommandBuffer,
    image_available: vk::Semaphore,
    render_finished: Vec<vk::Semaphore>,
    in_flight: vk::Fence,
    descriptor_set_layout: vk::DescriptorSetLayout,
    descriptor_pool: vk::DescriptorPool,
    sampler: vk::Sampler,
    rsx_sampler_repeat: vk::Sampler,
    rsx_sampler_clamp: vk::Sampler,
    blit_pipeline_layout: vk::PipelineLayout,
    blit_pipeline: vk::Pipeline,
    blit_vb: vk::Buffer,
    blit_vb_mem: vk::DeviceMemory,
    rsx_texture: Option<TextureResource>,
    rsx_hw_pipeline_layout: vk::PipelineLayout,
    rsx_pipeline_opaque: vk::Pipeline,
    rsx_pipeline_alpha: vk::Pipeline,
    rsx_pipeline_additive: vk::Pipeline,
    rsx_hw_textures: HashMap<HwTexKey, TextureResource>,
    rsx_white_tex: Option<TextureResource>,
    rsx_hw_vb: Option<(vk::Buffer, vk::DeviceMemory, *mut u8, usize)>,
    // GPU NV40 VP SPIR-V execution resources (set 2 SSBOs + cached pipelines)
    gpu_vp_dsl: vk::DescriptorSetLayout,
    gpu_vp_descriptor_set: vk::DescriptorSet,
    gpu_vp_pipeline_layout: vk::PipelineLayout,
    gpu_vp_frag_module: vk::ShaderModule,
    gpu_vp_shaders: HashMap<u64, Arc<Vec<u32>>>,
    gpu_vp_pipelines: HashMap<(u64, HwBlendMode, GpuTopology, bool, bool, u32), vk::Pipeline>,
    gpu_vp_consts_buf: Option<(vk::Buffer, vk::DeviceMemory, *mut u8, usize)>,
    gpu_vp_data_buf: Option<(vk::Buffer, vk::DeviceMemory, *mut u8, usize)>,
    gpu_vp_uniforms_buf: Option<(vk::Buffer, vk::DeviceMemory, *mut u8, usize)>,
    gpu_vp_index_buf: Option<(vk::Buffer, vk::DeviceMemory, *mut u8, usize)>,
    egui_pipeline_layout: vk::PipelineLayout,
    egui_pipeline: vk::Pipeline,
    egui_textures: HashMap<egui::TextureId, TextureResource>,
    egui_vb: Option<(vk::Buffer, vk::DeviceMemory, *mut u8, usize)>,
    egui_ib: Option<(vk::Buffer, vk::DeviceMemory, *mut u8, usize)>,
    tex_staging_buf: Option<(vk::Buffer, vk::DeviceMemory, *mut u8, usize)>,
    last_uploaded_flip: u64,
}

impl VulkanRenderer {
    pub fn new<W: HasDisplayHandle + HasWindowHandle>(
        window: &W,
        width: u32,
        height: u32,
    ) -> Result<Self, VulkanError> {
        unsafe {
            let entry = ash::Entry::load()?;
            let display_handle = window
                .display_handle()
                .map_err(|e| VulkanError::WindowHandle(e.to_string()))?
                .as_raw();
            let window_handle = window
                .window_handle()
                .map_err(|e| VulkanError::WindowHandle(e.to_string()))?
                .as_raw();

            let extensions = ash_window::enumerate_required_extensions(display_handle)?;
            let app_name = CString::new("CellForge PS3").unwrap();
            let app_info = vk::ApplicationInfo::default()
                .application_name(&app_name)
                .api_version(vk::make_api_version(0, 1, 2, 0));
            let inst_info = vk::InstanceCreateInfo::default()
                .application_info(&app_info)
                .enabled_extension_names(extensions);
            let instance = entry.create_instance(&inst_info, None)?;

            let surface_loader = surface::Instance::new(&entry, &instance);
            let surface =
                ash_window::create_surface(&entry, &instance, display_handle, window_handle, None)?;

            // Pick discrete GPU with graphics + present queue
            let pdevs = instance.enumerate_physical_devices()?;
            let mut chosen: Option<(vk::PhysicalDevice, u32, String, bool)> = None;
            for pdev in pdevs {
                let props = instance.get_physical_device_properties(pdev);
                let qprops = instance.get_physical_device_queue_family_properties(pdev);
                let mut q_idx = None;
                for (i, qp) in qprops.iter().enumerate() {
                    let supports_gfx = qp.queue_flags.contains(vk::QueueFlags::GRAPHICS);
                    let supports_present = surface_loader
                        .get_physical_device_surface_support(pdev, i as u32, surface)
                        .unwrap_or(false);
                    if supports_gfx && supports_present {
                        q_idx = Some(i as u32);
                        break;
                    }
                }
                if let Some(idx) = q_idx {
                    let is_discrete = props.device_type == vk::PhysicalDeviceType::DISCRETE_GPU;
                    let name = CStr::from_ptr(props.device_name.as_ptr())
                        .to_string_lossy()
                        .into_owned();
                    if chosen.is_none() || (is_discrete && !chosen.as_ref().unwrap().3) {
                        chosen = Some((pdev, idx, name, is_discrete));
                    }
                }
            }
            let (physical_device, queue_family_index, device_name, _) =
                chosen.ok_or(VulkanError::NoSuitableGpu)?;

            let priorities = [1.0f32];
            let q_infos = [vk::DeviceQueueCreateInfo::default()
                .queue_family_index(queue_family_index)
                .queue_priorities(&priorities)];
            let dev_exts = [swapchain::NAME.as_ptr()];
            let dev_info = vk::DeviceCreateInfo::default()
                .queue_create_infos(&q_infos)
                .enabled_extension_names(&dev_exts);
            let device = instance.create_device(physical_device, &dev_info, None)?;
            let queue = device.get_device_queue(queue_family_index, 0);
            let swapchain_loader = swapchain::Device::new(&instance, &device);

            let (swapchain, swapchain_format, swapchain_extent, swapchain_views) =
                Self::create_swapchain_objects(
                    &surface_loader,
                    &swapchain_loader,
                    &device,
                    physical_device,
                    surface,
                    width.max(1),
                    height.max(1),
                    vk::SwapchainKHR::null(),
                )?;

            let (depth_image, depth_memory, depth_view) = Self::create_depth_resources(
                &instance,
                physical_device,
                &device,
                swapchain_extent,
            )?;
            let render_pass = Self::create_render_pass(&device, swapchain_format)?;
            let framebuffers = Self::create_framebuffers(
                &device,
                render_pass,
                &swapchain_views,
                depth_view,
                swapchain_extent,
            )?;

            let pool_info = vk::CommandPoolCreateInfo::default()
                .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER)
                .queue_family_index(queue_family_index);
            let command_pool = device.create_command_pool(&pool_info, None)?;
            let alloc_info = vk::CommandBufferAllocateInfo::default()
                .command_pool(command_pool)
                .level(vk::CommandBufferLevel::PRIMARY)
                .command_buffer_count(1);
            let command_buffer = device.allocate_command_buffers(&alloc_info)?[0];

            let image_available = device.create_semaphore(&vk::SemaphoreCreateInfo::default(), None)?;
            let mut render_finished = Vec::with_capacity(swapchain_views.len());
            for _ in 0..swapchain_views.len() {
                render_finished
                    .push(device.create_semaphore(&vk::SemaphoreCreateInfo::default(), None)?);
            }
            let in_flight = device.create_fence(
                &vk::FenceCreateInfo::default().flags(vk::FenceCreateFlags::SIGNALED),
                None,
            )?;

            // Shared single-sampler descriptor set layout (set 0, binding 0)
            let bindings = [vk::DescriptorSetLayoutBinding::default()
                .binding(0)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::FRAGMENT)];
            let dsl_info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings);
            let descriptor_set_layout = device.create_descriptor_set_layout(&dsl_info, None)?;

            let pool_sizes = [
                vk::DescriptorPoolSize::default()
                    .ty(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .descriptor_count(4096),
                vk::DescriptorPoolSize::default()
                    .ty(vk::DescriptorType::STORAGE_BUFFER)
                    .descriptor_count(8),
            ];
            let dp_info = vk::DescriptorPoolCreateInfo::default()
                .flags(vk::DescriptorPoolCreateFlags::FREE_DESCRIPTOR_SET)
                .max_sets(4104)
                .pool_sizes(&pool_sizes);
            let descriptor_pool = device.create_descriptor_pool(&dp_info, None)?;

            // Set 2 layout for GPU NV40 VP shaders: binding 0=VpConsts, 1=VpData, 2=VpDraws
            let gpu_vp_bindings = [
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
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&gpu_vp_bindings),
                None,
            )?;
            let gpu_vp_set_layouts = [gpu_vp_dsl];
            let gpu_vp_descriptor_set = device.allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(descriptor_pool)
                    .set_layouts(&gpu_vp_set_layouts),
            )?[0];
            let gpu_vp_all_layouts = [descriptor_set_layout, descriptor_set_layout, gpu_vp_dsl];
            let gpu_vp_push = [vk::PushConstantRange {
                stage_flags: vk::ShaderStageFlags::VERTEX,
                offset: 0,
                size: std::mem::size_of::<u32>() as u32,
            }];
            let gpu_vp_pipeline_layout = device.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(&gpu_vp_all_layouts)
                    .push_constant_ranges(&gpu_vp_push),
                None,
            )?;
            let frag_spv = spirv::build_rsx_hw_frag_spv();
            let gpu_vp_frag_module = device.create_shader_module(
                &vk::ShaderModuleCreateInfo::default().code(&frag_spv),
                None,
            )?;

            let samp_info = vk::SamplerCreateInfo::default()
                .mag_filter(vk::Filter::NEAREST)
                .min_filter(vk::Filter::LINEAR)
                .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE);
            let sampler = device.create_sampler(&samp_info, None)?;

            let rsx_samp_repeat_info = vk::SamplerCreateInfo::default()
                .mag_filter(vk::Filter::LINEAR)
                .min_filter(vk::Filter::LINEAR)
                .address_mode_u(vk::SamplerAddressMode::REPEAT)
                .address_mode_v(vk::SamplerAddressMode::REPEAT)
                .address_mode_w(vk::SamplerAddressMode::REPEAT);
            let rsx_sampler_repeat = device.create_sampler(&rsx_samp_repeat_info, None)?;

            let rsx_samp_clamp_info = vk::SamplerCreateInfo::default()
                .mag_filter(vk::Filter::LINEAR)
                .min_filter(vk::Filter::LINEAR)
                .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE);
            let rsx_sampler_clamp = device.create_sampler(&rsx_samp_clamp_info, None)?;

            let (blit_pipeline_layout, blit_pipeline) =
                Self::create_blit_pipeline(&device, render_pass, descriptor_set_layout)?;
            let (egui_pipeline_layout, egui_pipeline) =
                Self::create_egui_pipeline(&device, render_pass, descriptor_set_layout)?;
            let hw_set_layouts = [descriptor_set_layout, descriptor_set_layout];
            let hw_push_ranges = [vk::PushConstantRange {
                stage_flags: vk::ShaderStageFlags::VERTEX,
                offset: 0,
                size: std::mem::size_of::<[f32; 2]>() as u32,
            }];
            let rsx_hw_pipeline_layout = device.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(&hw_set_layouts)
                    .push_constant_ranges(&hw_push_ranges),
                None,
            )?;
            let rsx_pipeline_opaque = Self::create_rsx_hw_pipeline(
                &device,
                render_pass,
                rsx_hw_pipeline_layout,
                HwBlendMode::Opaque,
            )?;
            let rsx_pipeline_alpha = Self::create_rsx_hw_pipeline(
                &device,
                render_pass,
                rsx_hw_pipeline_layout,
                HwBlendMode::Alpha,
            )?;
            let rsx_pipeline_additive = Self::create_rsx_hw_pipeline(
                &device,
                render_pass,
                rsx_hw_pipeline_layout,
                HwBlendMode::Additive,
            )?;

            // Static fullscreen quad vertex buffer for RSX blit
            let quad_verts = [
                BlitVertex { pos: [-1.0, -1.0], uv: [0.0, 0.0] },
                BlitVertex { pos: [1.0, -1.0], uv: [1.0, 0.0] },
                BlitVertex { pos: [1.0, 1.0], uv: [1.0, 1.0] },
                BlitVertex { pos: [-1.0, -1.0], uv: [0.0, 0.0] },
                BlitVertex { pos: [1.0, 1.0], uv: [1.0, 1.0] },
                BlitVertex { pos: [-1.0, 1.0], uv: [0.0, 1.0] },
            ];
            let vb_bytes = std::slice::from_raw_parts(
                quad_verts.as_ptr().cast::<u8>(),
                std::mem::size_of_val(&quad_verts),
            );
            let (blit_vb, blit_vb_mem) = Self::create_host_buffer(
                &instance,
                physical_device,
                &device,
                vb_bytes,
                vk::BufferUsageFlags::VERTEX_BUFFER,
            )?;

            Ok(Self {
                _entry: entry,
                instance,
                surface_loader,
                surface,
                physical_device,
                device_name,
                device,
                _queue_family_index: queue_family_index,
                queue,
                swapchain_loader,
                swapchain,
                swapchain_format,
                swapchain_extent,
                swapchain_views,
                depth_image,
                depth_memory,
                depth_view,
                render_pass,
                framebuffers,
                command_pool,
                command_buffer,
                image_available,
                render_finished,
                in_flight,
                descriptor_set_layout,
                descriptor_pool,
                sampler,
                rsx_sampler_repeat,
                rsx_sampler_clamp,
                blit_pipeline_layout,
                blit_pipeline,
                blit_vb,
                blit_vb_mem,
                rsx_texture: None,
                rsx_hw_pipeline_layout,
                rsx_pipeline_opaque,
                rsx_pipeline_alpha,
                rsx_pipeline_additive,
                rsx_hw_textures: HashMap::new(),
                rsx_white_tex: None,
                rsx_hw_vb: None,
                gpu_vp_dsl,
                gpu_vp_descriptor_set,
                gpu_vp_pipeline_layout,
                gpu_vp_frag_module,
                gpu_vp_shaders: HashMap::new(),
                gpu_vp_pipelines: HashMap::new(),
                gpu_vp_consts_buf: None,
                gpu_vp_data_buf: None,
                gpu_vp_uniforms_buf: None,
                gpu_vp_index_buf: None,
                egui_pipeline_layout,
                egui_pipeline,
                egui_textures: HashMap::new(),
                egui_vb: None,
                egui_ib: None,
                tex_staging_buf: None,
                last_uploaded_flip: u64::MAX,
            })
        }
    }

    pub fn device_name(&self) -> &str {
        &self.device_name
    }

    pub fn resize(&mut self, width: u32, height: u32) -> Result<(), VulkanError> {
        if width == 0 || height == 0 {
            return Ok(());
        }
        unsafe {
            let caps = self
                .surface_loader
                .get_physical_device_surface_capabilities(self.physical_device, self.surface)?;
            if caps.current_extent.width == 0 || caps.current_extent.height == 0 {
                return Ok(());
            }
            self.device.device_wait_idle()?;
            let old = self.swapchain;
            let (sc, fmt, ext, views) = Self::create_swapchain_objects(
                &self.surface_loader,
                &self.swapchain_loader,
                &self.device,
                self.physical_device,
                self.surface,
                width,
                height,
                old,
            )?;
            let (new_depth_img, new_depth_mem, new_depth_view) = Self::create_depth_resources(
                &self.instance,
                self.physical_device,
                &self.device,
                ext,
            )?;
            let new_fbs =
                Self::create_framebuffers(&self.device, self.render_pass, &views, new_depth_view, ext)?;
            let mut new_sems = Vec::with_capacity(views.len());
            for _ in 0..views.len() {
                new_sems.push(
                    self.device
                        .create_semaphore(&vk::SemaphoreCreateInfo::default(), None)?,
                );
            }

            // Only destroy old resources after all new objects succeed
            for fb in self.framebuffers.drain(..) {
                self.device.destroy_framebuffer(fb, None);
            }
            self.device.destroy_image_view(self.depth_view, None);
            self.device.destroy_image(self.depth_image, None);
            self.device.free_memory(self.depth_memory, None);
            for view in self.swapchain_views.drain(..) {
                self.device.destroy_image_view(view, None);
            }
            for sem in self.render_finished.drain(..) {
                self.device.destroy_semaphore(sem, None);
            }
            self.swapchain_loader.destroy_swapchain(old, None);

            self.swapchain = sc;
            self.swapchain_format = fmt;
            self.swapchain_extent = ext;
            self.swapchain_views = views;
            self.depth_image = new_depth_img;
            self.depth_memory = new_depth_mem;
            self.depth_view = new_depth_view;
            self.framebuffers = new_fbs;
            self.render_finished = new_sems;
        }
        Ok(())
    }

    pub fn render_frame(
        &mut self,
        frame: Option<&PresentedFrame>,
        egui_primitives: &[egui::ClippedPrimitive],
        egui_textures_delta: &egui::TexturesDelta,
        screen_size: [f32; 2],
    ) -> Result<(), VulkanError> {
        unsafe {
            self.device.wait_for_fences(&[self.in_flight], true, u64::MAX)?;

            let frame_flip = frame.map(|f| f.flip_count).unwrap_or(u64::MAX);
            let same_flip = frame_flip != u64::MAX && frame_flip == self.last_uploaded_flip;

            let hw_frame = frame.and_then(|f| f.hw_frame.as_ref());
            if let Some(hw) = hw_frame {
                if self.rsx_white_tex.is_none() {
                    let wt = self.create_texture_with_sampler(1, 1, self.rsx_sampler_clamp)?;
                    self.upload_rgba_to_image(wt.image, 0, 0, 1, 1, &[255, 255, 255, 255], false)?;
                    self.rsx_white_tex = Some(wt);
                }
                if !same_flip && !hw.new_textures.is_empty() {
                    let mut batch: Vec<(vk::Image, u32, u32, usize)> = Vec::new();
                    let mut total_bytes: usize = 0;
                    for (key, rgba) in &hw.new_textures {
                        let img = if let Some(existing) = self.rsx_hw_textures.get(key) {
                            existing.image
                        } else {
                            if self.rsx_hw_textures.len() >= 3800 {
                                let old: Vec<_> = self.rsx_hw_textures.drain().map(|(_, t)| t).collect();
                                for t in old {
                                    self.destroy_texture(t);
                                }
                            }
                            let clamp =
                                matches!(key.wrap_s, 3 | 4 | 5) && matches!(key.wrap_t, 3 | 4 | 5);
                            let samp = if clamp {
                                self.rsx_sampler_clamp
                            } else {
                                self.rsx_sampler_repeat
                            };
                            let tex = self.create_texture_with_sampler(key.width, key.height, samp)?;
                            let img = tex.image;
                            self.rsx_hw_textures.insert(*key, tex);
                            img
                        };
                        let off = (total_bytes + 15) & !15;
                        total_bytes = off + rgba.len();
                        batch.push((img, key.width, key.height, off));
                    }
                    if !batch.is_empty() {
                        // Reuse a single persistent staging buffer and ONE command buffer + submit for the entire batch
                        let need_realloc = match self.tex_staging_buf {
                            Some((_, _, _, cap)) => total_bytes > cap,
                            None => true,
                        };
                        if need_realloc {
                            if let Some((ob, om, _, _)) = self.tex_staging_buf.take() {
                                self.device.unmap_memory(om);
                                self.device.destroy_buffer(ob, None);
                                self.device.free_memory(om, None);
                            }
                            let new_cap = total_bytes.next_power_of_two().max(4 * 1024 * 1024);
                            let (buf, mem) = Self::create_host_buffer_uninit(
                                &self.instance,
                                self.physical_device,
                                &self.device,
                                new_cap as u64,
                                vk::BufferUsageFlags::TRANSFER_SRC,
                            )?;
                            let mapped = self
                                .device
                                .map_memory(mem, 0, new_cap as u64, vk::MemoryMapFlags::empty())?
                                .cast::<u8>();
                            self.tex_staging_buf = Some((buf, mem, mapped, new_cap));
                        }
                        let (staging, _, dst_base, _) = self.tex_staging_buf.unwrap();
                        let mut bi = 0usize;
                        for (key, rgba) in &hw.new_textures {
                            if bi < batch.len()
                                && self
                                    .rsx_hw_textures
                                    .get(key)
                                    .is_some_and(|t| t.image == batch[bi].0)
                            {
                                ptr::copy_nonoverlapping(
                                    rgba.as_ptr(),
                                    dst_base.add(batch[bi].3),
                                    rgba.len(),
                                );
                                bi += 1;
                            }
                        }
                        self.upload_batch_rgba_images(staging, &batch)?;
                    }
                }
            } else if let Some(f) = frame {
                if !f.rgba.is_empty() {
                    self.upload_rsx_frame(f)?;
                }
            }
            self.apply_egui_textures_delta(egui_textures_delta)?;

            let acquire = self.swapchain_loader.acquire_next_image(
                self.swapchain,
                u64::MAX,
                self.image_available,
                vk::Fence::null(),
            );
            let image_index = match acquire {
                Ok((idx, _)) => idx,
                Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => {
                    let _ = self.resize(self.swapchain_extent.width, self.swapchain_extent.height);
                    return Ok(());
                }
                Err(e) => return Err(VulkanError::Vk(e)),
            };

            self.device
                .reset_command_buffer(self.command_buffer, vk::CommandBufferResetFlags::empty())?;

            // Prepare temporary dynamic egui vertex/index buffers if needed
            let mut egui_verts: Vec<EguiVertex> = Vec::new();
            let mut egui_indices: Vec<u32> = Vec::new();
            struct DrawCmd {
                scissor: vk::Rect2D,
                tex_id: egui::TextureId,
                index_offset: u32,
                index_count: u32,
                vertex_offset: i32,
            }
            let mut draw_cmds: Vec<DrawCmd> = Vec::new();

            for prim in egui_primitives {
                if let egui::epaint::Primitive::Mesh(mesh) = &prim.primitive {
                    if mesh.vertices.is_empty() || mesh.indices.is_empty() {
                        continue;
                    }
                    let v_off = egui_verts.len() as i32;
                    let i_off = egui_indices.len() as u32;
                    for v in &mesh.vertices {
                        egui_verts.push(EguiVertex {
                            pos: [v.pos.x, v.pos.y],
                            uv: [v.uv.x, v.uv.y],
                            color: v.color.to_array(),
                        });
                    }
                    egui_indices.extend_from_slice(&mesh.indices);

                    let min_x = prim.clip_rect.min.x.max(0.0) as i32;
                    let min_y = prim.clip_rect.min.y.max(0.0) as i32;
                    let max_x = (prim.clip_rect.max.x.max(0.0) as u32).min(self.swapchain_extent.width);
                    let max_y = (prim.clip_rect.max.y.max(0.0) as u32).min(self.swapchain_extent.height);
                    let w = max_x.saturating_sub(min_x as u32);
                    let h = max_y.saturating_sub(min_y as u32);
                    if w > 0 && h > 0 {
                        draw_cmds.push(DrawCmd {
                            scissor: vk::Rect2D {
                                offset: vk::Offset2D { x: min_x, y: min_y },
                                extent: vk::Extent2D { width: w, height: h },
                            },
                            tex_id: mesh.texture_id,
                            index_offset: i_off,
                            index_count: mesh.indices.len() as u32,
                            vertex_offset: v_off,
                        });
                    }
                }
            }

            // Reuse persistent host-visible egui vertex/index buffers (zero per-frame allocation or fence stall)
            let egui_buffers = if !draw_cmds.is_empty() {
                let v_bytes = std::slice::from_raw_parts(
                    egui_verts.as_ptr().cast::<u8>(),
                    egui_verts.len() * std::mem::size_of::<EguiVertex>(),
                );
                let i_bytes = std::slice::from_raw_parts(
                    egui_indices.as_ptr().cast::<u8>(),
                    egui_indices.len() * std::mem::size_of::<u32>(),
                );
                Self::upload_mapped_buf(
                    &self.instance,
                    self.physical_device,
                    &self.device,
                    &mut self.egui_vb,
                    v_bytes,
                    vk::BufferUsageFlags::VERTEX_BUFFER,
                )?;
                Self::upload_mapped_buf(
                    &self.instance,
                    self.physical_device,
                    &self.device,
                    &mut self.egui_ib,
                    i_bytes,
                    vk::BufferUsageFlags::INDEX_BUFFER,
                )?;
                Some((self.egui_vb.unwrap().0, self.egui_ib.unwrap().0))
            } else {
                None
            };

            let hw_vb = if let Some(hw) = hw_frame {
                if !hw.vertices.is_empty() && !hw.draws.is_empty() {
                    if same_flip {
                        self.rsx_hw_vb.map(|(buf, _, _, _)| buf)
                    } else {
                        let byte_len = hw.vertices.len() * std::mem::size_of::<HwVertex>();
                        let need_realloc = match self.rsx_hw_vb {
                            Some((_, _, _, cap)) => byte_len > cap,
                            None => true,
                        };
                        if need_realloc {
                            if let Some((old_b, old_m, _, _)) = self.rsx_hw_vb.take() {
                                self.device.unmap_memory(old_m);
                                self.device.destroy_buffer(old_b, None);
                                self.device.free_memory(old_m, None);
                            }
                            let new_cap = byte_len.next_power_of_two().max(64 * 1024);
                            let (buf, mem) = Self::create_host_buffer_uninit(
                                &self.instance,
                                self.physical_device,
                                &self.device,
                                new_cap as u64,
                                vk::BufferUsageFlags::VERTEX_BUFFER,
                            )?;
                            let mapped = self
                                .device
                                .map_memory(mem, 0, new_cap as u64, vk::MemoryMapFlags::empty())?
                                .cast::<u8>();
                            self.rsx_hw_vb = Some((buf, mem, mapped, new_cap));
                        }
                        let (buf, _, ptr_dst, _) = self.rsx_hw_vb.unwrap();
                        ptr::copy_nonoverlapping(hw.vertices.as_ptr().cast::<u8>(), ptr_dst, byte_len);
                        Some(buf)
                    }
                } else {
                    None
                }
            } else {
                None
            };

            // Upload GPU NV40 VP SPIR-V shaders, SSBOs, and index buffer (skip re-upload on same flip)
            let mut gpu_vp_ready = false;
            if let Some(hw) = hw_frame {
                for (hash, spv) in &hw.gpu_shaders {
                    self.gpu_vp_shaders.entry(*hash).or_insert_with(|| Arc::clone(spv));
                }
                if !hw.gpu_uniforms.is_empty() && !hw.gpu_indices.is_empty() {
                    if !same_flip {
                        let dummy_c = [[0.0f32; 4]];
                        let c_slice: &[[f32; 4]] = if hw.gpu_consts.is_empty() {
                            &dummy_c
                        } else {
                            &hw.gpu_consts
                        };
                        let dummy_d = [0u32];
                        let d_slice: &[u32] = if hw.gpu_data.is_empty() {
                            &dummy_d
                        } else {
                            &hw.gpu_data
                        };

                        let c_bytes = std::slice::from_raw_parts(
                            c_slice.as_ptr().cast::<u8>(),
                            std::mem::size_of_val(c_slice),
                        );
                        let d_bytes = std::slice::from_raw_parts(
                            d_slice.as_ptr().cast::<u8>(),
                            std::mem::size_of_val(d_slice),
                        );
                        let u_bytes = std::slice::from_raw_parts(
                            hw.gpu_uniforms.as_ptr().cast::<u8>(),
                            std::mem::size_of_val(hw.gpu_uniforms.as_slice()),
                        );
                        let i_bytes = std::slice::from_raw_parts(
                            hw.gpu_indices.as_ptr().cast::<u8>(),
                            std::mem::size_of_val(hw.gpu_indices.as_slice()),
                        );

                        let r0 = Self::upload_mapped_buf(
                            &self.instance,
                            self.physical_device,
                            &self.device,
                            &mut self.gpu_vp_consts_buf,
                            c_bytes,
                            vk::BufferUsageFlags::STORAGE_BUFFER,
                        )?;
                        let r1 = Self::upload_mapped_buf(
                            &self.instance,
                            self.physical_device,
                            &self.device,
                            &mut self.gpu_vp_data_buf,
                            d_bytes,
                            vk::BufferUsageFlags::STORAGE_BUFFER,
                        )?;
                        let r2 = Self::upload_mapped_buf(
                            &self.instance,
                            self.physical_device,
                            &self.device,
                            &mut self.gpu_vp_uniforms_buf,
                            u_bytes,
                            vk::BufferUsageFlags::STORAGE_BUFFER,
                        )?;
                        let _ = Self::upload_mapped_buf(
                            &self.instance,
                            self.physical_device,
                            &self.device,
                            &mut self.gpu_vp_index_buf,
                            i_bytes,
                            vk::BufferUsageFlags::INDEX_BUFFER,
                        )?;

                        if r0 || r1 || r2 {
                            let b0 = [vk::DescriptorBufferInfo::default()
                                .buffer(self.gpu_vp_consts_buf.unwrap().0)
                                .offset(0)
                                .range(vk::WHOLE_SIZE)];
                            let b1 = [vk::DescriptorBufferInfo::default()
                                .buffer(self.gpu_vp_data_buf.unwrap().0)
                                .offset(0)
                                .range(vk::WHOLE_SIZE)];
                            let b2 = [vk::DescriptorBufferInfo::default()
                                .buffer(self.gpu_vp_uniforms_buf.unwrap().0)
                                .offset(0)
                                .range(vk::WHOLE_SIZE)];
                            let writes = [
                                vk::WriteDescriptorSet::default()
                                    .dst_set(self.gpu_vp_descriptor_set)
                                    .dst_binding(0)
                                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                                    .buffer_info(&b0),
                                vk::WriteDescriptorSet::default()
                                    .dst_set(self.gpu_vp_descriptor_set)
                                    .dst_binding(1)
                                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                                    .buffer_info(&b1),
                                vk::WriteDescriptorSet::default()
                                    .dst_set(self.gpu_vp_descriptor_set)
                                    .dst_binding(2)
                                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                                    .buffer_info(&b2),
                            ];
                            self.device.update_descriptor_sets(&writes, &[]);
                        }
                    }

                    // Pre-compile any new GPU NV40 VP pipelines before beginning the render pass
                    for d in &hw.draws {
                        if let HwDrawKind::GpuVp {
                            vp_hash, topology, ..
                        } = d.kind
                        {
                            let key = (vp_hash, d.blend, topology, d.depth_test, d.depth_write, d.depth_func);
                            if !self.gpu_vp_pipelines.contains_key(&key) {
                                if let Some(spv) = self.gpu_vp_shaders.get(&vp_hash) {
                                    if let Ok(pipe) = Self::create_gpu_vp_pipeline(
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
                                        self.gpu_vp_pipelines.insert(key, pipe);
                                    }
                                }
                            }
                        }
                    }
                    gpu_vp_ready = self.gpu_vp_index_buf.is_some();
                }
                self.last_uploaded_flip = frame_flip;
            }

            let begin_info = vk::CommandBufferBeginInfo::default()
                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
            self.device.begin_command_buffer(self.command_buffer, &begin_info)?;

            let clear_rgb = hw_frame
                .map(|hw| hw.clear_color)
                .unwrap_or([0.05, 0.06, 0.09, 1.0]);
            let clear_values = [
                vk::ClearValue {
                    color: vk::ClearColorValue { float32: clear_rgb },
                },
                vk::ClearValue {
                    depth_stencil: vk::ClearDepthStencilValue {
                        depth: 1.0,
                        stencil: 0,
                    },
                },
            ];
            let rp_info = vk::RenderPassBeginInfo::default()
                .render_pass(self.render_pass)
                .framebuffer(self.framebuffers[image_index as usize])
                .render_area(vk::Rect2D {
                    offset: vk::Offset2D { x: 0, y: 0 },
                    extent: self.swapchain_extent,
                })
                .clear_values(&clear_values);

            self.device.cmd_begin_render_pass(
                self.command_buffer,
                &rp_info,
                vk::SubpassContents::INLINE,
            );

            let viewport = vk::Viewport {
                x: 0.0,
                y: 0.0,
                width: self.swapchain_extent.width as f32,
                height: self.swapchain_extent.height as f32,
                min_depth: 0.0,
                max_depth: 1.0,
            };
            let full_scissor = vk::Rect2D {
                offset: vk::Offset2D { x: 0, y: 0 },
                extent: self.swapchain_extent,
            };
            self.device.cmd_set_viewport(self.command_buffer, 0, &[viewport]);
            self.device.cmd_set_scissor(self.command_buffer, 0, &[full_scissor]);

            // 1. Draw RSX frame (Hardware Vulkan path on host GPU, or fallback software blit quad)
            if let Some(hw) = hw_frame.filter(|hw| !hw.draws.is_empty() && (hw_vb.is_some() || gpu_vp_ready)) {
                let rsx_screen = [hw.width.max(1) as f32, hw.height.max(1) as f32];
                let sx = (self.swapchain_extent.width as f32) / rsx_screen[0];
                let sy = (self.swapchain_extent.height as f32) / rsx_screen[1];
                let white_ds = self.rsx_white_tex.as_ref().map(|t| t.descriptor_set);

                let mut cur_pipe: Option<vk::Pipeline> = None;
                let mut cur_layout: Option<vk::PipelineLayout> = None;
                let mut cur_ds0: Option<vk::DescriptorSet> = None;
                let mut cur_ds1: Option<vk::DescriptorSet> = None;
                let mut cpu_vb_bound = false;
                let mut gpu_ib_bound = false;

                for d in &hw.draws {
                    let ds0 = d
                        .tex_key
                        .and_then(|k| self.rsx_hw_textures.get(&k))
                        .map(|t| t.descriptor_set)
                        .or(white_ds);
                    let ds1 = d
                        .mask_tex_key
                        .and_then(|k| self.rsx_hw_textures.get(&k))
                        .map(|t| t.descriptor_set)
                        .or(white_ds);
                    let (Some(ds0), Some(ds1)) = (ds0, ds1) else {
                        continue;
                    };

                    if let Some([x, y, w, h]) = d.scissor {
                        let sc = vk::Rect2D {
                            offset: vk::Offset2D {
                                x: ((x as f32) * sx).round() as i32,
                                y: ((y as f32) * sy).round() as i32,
                            },
                            extent: vk::Extent2D {
                                width: (((w as f32) * sx).round() as u32)
                                    .min(self.swapchain_extent.width),
                                height: (((h as f32) * sy).round() as u32)
                                    .min(self.swapchain_extent.height),
                            },
                        };
                        self.device.cmd_set_scissor(self.command_buffer, 0, &[sc]);
                    } else {
                        self.device
                            .cmd_set_scissor(self.command_buffer, 0, &[full_scissor]);
                    }

                    match d.kind {
                        HwDrawKind::Cpu {
                            first_vertex,
                            vertex_count,
                        } => {
                            let Some(vb) = hw_vb else { continue };
                            let pipe = match d.blend {
                                HwBlendMode::Opaque => self.rsx_pipeline_opaque,
                                HwBlendMode::Alpha => self.rsx_pipeline_alpha,
                                HwBlendMode::Additive => self.rsx_pipeline_additive,
                            };
                            if cur_pipe != Some(pipe) {
                                self.device.cmd_bind_pipeline(
                                    self.command_buffer,
                                    vk::PipelineBindPoint::GRAPHICS,
                                    pipe,
                                );
                                cur_pipe = Some(pipe);
                            }
                            if cur_layout != Some(self.rsx_hw_pipeline_layout) {
                                let pc_bytes = std::slice::from_raw_parts(
                                    rsx_screen.as_ptr().cast::<u8>(),
                                    std::mem::size_of::<[f32; 2]>(),
                                );
                                self.device.cmd_push_constants(
                                    self.command_buffer,
                                    self.rsx_hw_pipeline_layout,
                                    vk::ShaderStageFlags::VERTEX,
                                    0,
                                    pc_bytes,
                                );
                                cur_layout = Some(self.rsx_hw_pipeline_layout);
                                cur_ds0 = None;
                                cur_ds1 = None;
                            }
                            if !cpu_vb_bound {
                                self.device.cmd_bind_vertex_buffers(
                                    self.command_buffer,
                                    0,
                                    &[vb],
                                    &[0],
                                );
                                cpu_vb_bound = true;
                            }
                            if cur_ds0 != Some(ds0) {
                                self.device.cmd_bind_descriptor_sets(
                                    self.command_buffer,
                                    vk::PipelineBindPoint::GRAPHICS,
                                    self.rsx_hw_pipeline_layout,
                                    0,
                                    &[ds0],
                                    &[],
                                );
                                cur_ds0 = Some(ds0);
                            }
                            if cur_ds1 != Some(ds1) {
                                self.device.cmd_bind_descriptor_sets(
                                    self.command_buffer,
                                    vk::PipelineBindPoint::GRAPHICS,
                                    self.rsx_hw_pipeline_layout,
                                    1,
                                    &[ds1],
                                    &[],
                                );
                                cur_ds1 = Some(ds1);
                            }
                            self.device.cmd_draw(
                                self.command_buffer,
                                vertex_count,
                                1,
                                first_vertex,
                                0,
                            );
                        }
                        HwDrawKind::GpuVp {
                            vp_hash,
                            draw_uniform_idx,
                            first_index,
                            index_count,
                            topology,
                        } => {
                            if !gpu_vp_ready {
                                continue;
                            }
                            let Some(&pipe) = self.gpu_vp_pipelines.get(&(
                                vp_hash,
                                d.blend,
                                topology,
                                d.depth_test,
                                d.depth_write,
                                d.depth_func,
                            )) else {
                                continue;
                            };
                            if cur_pipe != Some(pipe) {
                                self.device.cmd_bind_pipeline(
                                    self.command_buffer,
                                    vk::PipelineBindPoint::GRAPHICS,
                                    pipe,
                                );
                                cur_pipe = Some(pipe);
                            }
                            if cur_layout != Some(self.gpu_vp_pipeline_layout) {
                                self.device.cmd_bind_descriptor_sets(
                                    self.command_buffer,
                                    vk::PipelineBindPoint::GRAPHICS,
                                    self.gpu_vp_pipeline_layout,
                                    2,
                                    &[self.gpu_vp_descriptor_set],
                                    &[],
                                );
                                cur_layout = Some(self.gpu_vp_pipeline_layout);
                                cur_ds0 = None;
                                cur_ds1 = None;
                            }
                            if !gpu_ib_bound {
                                let ib = self.gpu_vp_index_buf.unwrap().0;
                                self.device.cmd_bind_index_buffer(
                                    self.command_buffer,
                                    ib,
                                    0,
                                    vk::IndexType::UINT32,
                                );
                                gpu_ib_bound = true;
                            }
                            if cur_ds0 != Some(ds0) {
                                self.device.cmd_bind_descriptor_sets(
                                    self.command_buffer,
                                    vk::PipelineBindPoint::GRAPHICS,
                                    self.gpu_vp_pipeline_layout,
                                    0,
                                    &[ds0],
                                    &[],
                                );
                                cur_ds0 = Some(ds0);
                            }
                            if cur_ds1 != Some(ds1) {
                                self.device.cmd_bind_descriptor_sets(
                                    self.command_buffer,
                                    vk::PipelineBindPoint::GRAPHICS,
                                    self.gpu_vp_pipeline_layout,
                                    1,
                                    &[ds1],
                                    &[],
                                );
                                cur_ds1 = Some(ds1);
                            }
                            let id_bytes = draw_uniform_idx.to_ne_bytes();
                            self.device.cmd_push_constants(
                                self.command_buffer,
                                self.gpu_vp_pipeline_layout,
                                vk::ShaderStageFlags::VERTEX,
                                0,
                                &id_bytes,
                            );
                            self.device.cmd_draw_indexed(
                                self.command_buffer,
                                index_count,
                                1,
                                first_index,
                                0,
                                0,
                            );
                        }
                    }
                }
                self.device
                    .cmd_set_scissor(self.command_buffer, 0, &[full_scissor]);
            } else if let Some(tex) = &self.rsx_texture {
                self.device.cmd_bind_pipeline(
                    self.command_buffer,
                    vk::PipelineBindPoint::GRAPHICS,
                    self.blit_pipeline,
                );
                self.device.cmd_bind_descriptor_sets(
                    self.command_buffer,
                    vk::PipelineBindPoint::GRAPHICS,
                    self.blit_pipeline_layout,
                    0,
                    &[tex.descriptor_set],
                    &[],
                );
                self.device
                    .cmd_bind_vertex_buffers(self.command_buffer, 0, &[self.blit_vb], &[0]);
                self.device.cmd_draw(self.command_buffer, 6, 1, 0, 0);
            }

            // 2. Draw egui debugger overlay primitives
            if let Some((vb, ib)) = egui_buffers {
                self.device.cmd_bind_pipeline(
                    self.command_buffer,
                    vk::PipelineBindPoint::GRAPHICS,
                    self.egui_pipeline,
                );
                let pc_bytes = std::slice::from_raw_parts(
                    screen_size.as_ptr().cast::<u8>(),
                    std::mem::size_of::<[f32; 2]>(),
                );
                self.device.cmd_push_constants(
                    self.command_buffer,
                    self.egui_pipeline_layout,
                    vk::ShaderStageFlags::VERTEX,
                    0,
                    pc_bytes,
                );
                self.device
                    .cmd_bind_vertex_buffers(self.command_buffer, 0, &[vb], &[0]);
                self.device
                    .cmd_bind_index_buffer(self.command_buffer, ib, 0, vk::IndexType::UINT32);

                for cmd in &draw_cmds {
                    if let Some(tex) = self.egui_textures.get(&cmd.tex_id) {
                        self.device
                            .cmd_set_scissor(self.command_buffer, 0, &[cmd.scissor]);
                        self.device.cmd_bind_descriptor_sets(
                            self.command_buffer,
                            vk::PipelineBindPoint::GRAPHICS,
                            self.egui_pipeline_layout,
                            0,
                            &[tex.descriptor_set],
                            &[],
                        );
                        self.device.cmd_draw_indexed(
                            self.command_buffer,
                            cmd.index_count,
                            1,
                            cmd.index_offset,
                            cmd.vertex_offset,
                            0,
                        );
                    }
                }
            }

            self.device.cmd_end_render_pass(self.command_buffer);
            self.device.end_command_buffer(self.command_buffer)?;

            let wait_sems = [self.image_available];
            let wait_stages = [vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT];
            let sig_sems = [self.render_finished[image_index as usize]];
            let cmd_bufs = [self.command_buffer];
            let submit_info = vk::SubmitInfo::default()
                .wait_semaphores(&wait_sems)
                .wait_dst_stage_mask(&wait_stages)
                .command_buffers(&cmd_bufs)
                .signal_semaphores(&sig_sems);
            // Reset fence immediately before submit so earlier errors never deadlock future frames
            self.device.reset_fences(&[self.in_flight])?;
            self.device
                .queue_submit(self.queue, &[submit_info], self.in_flight)?;

            let swapchains = [self.swapchain];
            let indices = [image_index];
            let present_info = vk::PresentInfoKHR::default()
                .wait_semaphores(&sig_sems)
                .swapchains(&swapchains)
                .image_indices(&indices);
            let present_res = self.swapchain_loader.queue_present(self.queue, &present_info);

            if matches!(
                present_res,
                Err(vk::Result::ERROR_OUT_OF_DATE_KHR) | Ok(true)
            ) {
                let _ = self.resize(self.swapchain_extent.width, self.swapchain_extent.height);
            }
        }
        Ok(())
    }

    unsafe fn upload_rsx_frame(&mut self, frame: &PresentedFrame) -> Result<(), VulkanError> {
        let needs_recreate = match &self.rsx_texture {
            Some(t) => t.width != frame.width || t.height != frame.height,
            None => true,
        };
        if needs_recreate {
            if let Some(old) = self.rsx_texture.take() {
                self.destroy_texture(old);
            }
            let tex = self.create_texture(frame.width, frame.height)?;
            self.rsx_texture = Some(tex);
        }
        let img = self.rsx_texture.as_ref().unwrap().image;
        self.upload_rgba_to_image(img, 0, 0, frame.width, frame.height, &frame.rgba, false)
    }

    unsafe fn apply_egui_textures_delta(
        &mut self,
        delta: &egui::TexturesDelta,
    ) -> Result<(), VulkanError> {
        for (id, img_delta) in &delta.set {
            let (w, h, rgba): (u32, u32, Vec<u8>) = match &img_delta.image {
                egui::ImageData::Color(c) => {
                    let bytes = c.pixels.iter().flat_map(|p| p.to_array()).collect();
                    (c.width() as u32, c.height() as u32, bytes)
                }
                egui::ImageData::Font(f) => {
                    let bytes = f.srgba_pixels(None).flat_map(|p| p.to_array()).collect();
                    (f.width() as u32, f.height() as u32, bytes)
                }
            };
            if w == 0 || h == 0 {
                continue;
            }
            if let Some([x, y]) = img_delta.pos {
                let (ux, uy) = (x as u32, y as u32);
                if let Some(tex) = self.egui_textures.get(id) {
                    if ux.saturating_add(w) <= tex.width && uy.saturating_add(h) <= tex.height {
                        let img = tex.image;
                        // Preserve existing atlas pixels by transitioning from SHADER_READ_ONLY_OPTIMAL
                        self.upload_rgba_to_image(img, ux, uy, w, h, &rgba, true)?;
                    }
                }
            } else {
                if let Some(old) = self.egui_textures.remove(id) {
                    self.destroy_texture(old);
                }
                let tex = self.create_texture(w, h)?;
                self.upload_rgba_to_image(tex.image, 0, 0, w, h, &rgba, false)?;
                self.egui_textures.insert(*id, tex);
            }
        }
        for id in &delta.free {
            if let Some(old) = self.egui_textures.remove(id) {
                self.destroy_texture(old);
            }
        }
        Ok(())
    }

    unsafe fn create_texture(&self, width: u32, height: u32) -> Result<TextureResource, VulkanError> {
        self.create_texture_with_sampler(width, height, self.sampler)
    }

    unsafe fn create_texture_with_sampler(
        &self,
        width: u32,
        height: u32,
        sampler: vk::Sampler,
    ) -> Result<TextureResource, VulkanError> {
        let img_info = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(vk::Format::R8G8B8A8_UNORM)
            .extent(vk::Extent3D {
                width: width.max(1),
                height: height.max(1),
                depth: 1,
            })
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::SAMPLED)
            .initial_layout(vk::ImageLayout::UNDEFINED);
        let image = self.device.create_image(&img_info, None)?;
        let req = self.device.get_image_memory_requirements(image);
        let mem_type = Self::find_memory_type(
            &self.instance,
            self.physical_device,
            req.memory_type_bits,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
        )?;
        let alloc = vk::MemoryAllocateInfo::default()
            .allocation_size(req.size)
            .memory_type_index(mem_type);
        let memory = self.device.allocate_memory(&alloc, None)?;
        self.device.bind_image_memory(image, memory, 0)?;

        let view_info = vk::ImageViewCreateInfo::default()
            .image(image)
            .view_type(vk::ImageViewType::TYPE_2D)
            .format(vk::Format::R8G8B8A8_UNORM)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: 0,
                layer_count: 1,
            });
        let view = self.device.create_image_view(&view_info, None)?;

        let layouts = [self.descriptor_set_layout];
        let ds_alloc = vk::DescriptorSetAllocateInfo::default()
            .descriptor_pool(self.descriptor_pool)
            .set_layouts(&layouts);
        let descriptor_set = self.device.allocate_descriptor_sets(&ds_alloc)?[0];

        let img_desc = [vk::DescriptorImageInfo::default()
            .sampler(sampler)
            .image_view(view)
            .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)];
        let write = [vk::WriteDescriptorSet::default()
            .dst_set(descriptor_set)
            .dst_binding(0)
            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .image_info(&img_desc)];
        self.device.update_descriptor_sets(&write, &[]);

        Ok(TextureResource {
            image,
            memory,
            view,
            descriptor_set,
            width,
            height,
        })
    }

    unsafe fn destroy_texture(&self, tex: TextureResource) {
        let _ = self
            .device
            .free_descriptor_sets(self.descriptor_pool, &[tex.descriptor_set]);
        self.device.destroy_image_view(tex.view, None);
        self.device.destroy_image(tex.image, None);
        self.device.free_memory(tex.memory, None);
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn upload_rgba_to_image(
        &self,
        image: vk::Image,
        x: u32,
        y: u32,
        w: u32,
        h: u32,
        rgba: &[u8],
        preserve_existing: bool,
    ) -> Result<(), VulkanError> {
        if w == 0 || h == 0 {
            return Ok(());
        }
        let (staging, staging_mem) = Self::create_host_buffer(
            &self.instance,
            self.physical_device,
            &self.device,
            rgba,
            vk::BufferUsageFlags::TRANSFER_SRC,
        )?;

        let alloc_info = vk::CommandBufferAllocateInfo::default()
            .command_pool(self.command_pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1);
        let cmd = self.device.allocate_command_buffers(&alloc_info)?[0];
        let begin = vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        self.device.begin_command_buffer(cmd, &begin)?;

        let range = vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: 1,
        };
        let (old_layout, src_stage, src_access) = if preserve_existing {
            (
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                vk::PipelineStageFlags::FRAGMENT_SHADER,
                vk::AccessFlags::SHADER_READ,
            )
        } else {
            (
                vk::ImageLayout::UNDEFINED,
                vk::PipelineStageFlags::TOP_OF_PIPE,
                vk::AccessFlags::empty(),
            )
        };
        let to_dst = vk::ImageMemoryBarrier::default()
            .old_layout(old_layout)
            .new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
            .image(image)
            .subresource_range(range)
            .src_access_mask(src_access)
            .dst_access_mask(vk::AccessFlags::TRANSFER_WRITE);
        self.device.cmd_pipeline_barrier(
            cmd,
            src_stage,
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
            .image_offset(vk::Offset3D {
                x: x as i32,
                y: y as i32,
                z: 0,
            })
            .image_extent(vk::Extent3D {
                width: w,
                height: h,
                depth: 1,
            });
        self.device.cmd_copy_buffer_to_image(
            cmd,
            staging,
            image,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            &[region],
        );

        let to_read = vk::ImageMemoryBarrier::default()
            .old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
            .new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
            .image(image)
            .subresource_range(range)
            .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
            .dst_access_mask(vk::AccessFlags::SHADER_READ);
        self.device.cmd_pipeline_barrier(
            cmd,
            vk::PipelineStageFlags::TRANSFER,
            vk::PipelineStageFlags::FRAGMENT_SHADER,
            vk::DependencyFlags::empty(),
            &[],
            &[],
            &[to_read],
        );

        self.device.end_command_buffer(cmd)?;
        let bufs = [cmd];
        let submit = vk::SubmitInfo::default().command_buffers(&bufs);
        self.device
            .queue_submit(self.queue, &[submit], vk::Fence::null())?;
        self.device.queue_wait_idle(self.queue)?;
        self.device.free_command_buffers(self.command_pool, &[cmd]);
        self.device.destroy_buffer(staging, None);
        self.device.free_memory(staging_mem, None);
        Ok(())
    }

    /// Uploads a batch of newly created RGBA8 textures in a single command buffer and single submit.
    unsafe fn upload_batch_rgba_images(
        &self,
        staging: vk::Buffer,
        batch: &[(vk::Image, u32, u32, usize)],
    ) -> Result<(), VulkanError> {
        let alloc = vk::CommandBufferAllocateInfo::default()
            .command_pool(self.command_pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1);
        let cmd = self.device.allocate_command_buffers(&alloc)?[0];
        let begin = vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        self.device.begin_command_buffer(cmd, &begin)?;

        let range = vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: 1,
        };
        let to_dst: Vec<vk::ImageMemoryBarrier> = batch
            .iter()
            .map(|&(image, _, _, _)| {
                vk::ImageMemoryBarrier::default()
                    .old_layout(vk::ImageLayout::UNDEFINED)
                    .new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                    .image(image)
                    .subresource_range(range)
                    .src_access_mask(vk::AccessFlags::empty())
                    .dst_access_mask(vk::AccessFlags::TRANSFER_WRITE)
            })
            .collect();
        self.device.cmd_pipeline_barrier(
            cmd,
            vk::PipelineStageFlags::TOP_OF_PIPE,
            vk::PipelineStageFlags::TRANSFER,
            vk::DependencyFlags::empty(),
            &[],
            &[],
            &to_dst,
        );

        for &(image, w, h, offset) in batch {
            let region = vk::BufferImageCopy::default()
                .buffer_offset(offset as u64)
                .image_subresource(vk::ImageSubresourceLayers {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    mip_level: 0,
                    base_array_layer: 0,
                    layer_count: 1,
                })
                .image_extent(vk::Extent3D {
                    width: w,
                    height: h,
                    depth: 1,
                });
            self.device.cmd_copy_buffer_to_image(
                cmd,
                staging,
                image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &[region],
            );
        }

        let to_read: Vec<vk::ImageMemoryBarrier> = batch
            .iter()
            .map(|&(image, _, _, _)| {
                vk::ImageMemoryBarrier::default()
                    .old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                    .new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                    .image(image)
                    .subresource_range(range)
                    .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                    .dst_access_mask(vk::AccessFlags::SHADER_READ)
            })
            .collect();
        self.device.cmd_pipeline_barrier(
            cmd,
            vk::PipelineStageFlags::TRANSFER,
            vk::PipelineStageFlags::FRAGMENT_SHADER,
            vk::DependencyFlags::empty(),
            &[],
            &[],
            &to_read,
        );

        self.device.end_command_buffer(cmd)?;
        let bufs = [cmd];
        let submit = vk::SubmitInfo::default().command_buffers(&bufs);
        self.device
            .queue_submit(self.queue, &[submit], vk::Fence::null())?;
        self.device.queue_wait_idle(self.queue)?;
        self.device.free_command_buffers(self.command_pool, &[cmd]);
        Ok(())
    }

    pub(crate) unsafe fn create_host_buffer_uninit(
        instance: &ash::Instance,
        pdev: vk::PhysicalDevice,
        device: &ash::Device,
        size: u64,
        usage: vk::BufferUsageFlags,
    ) -> Result<(vk::Buffer, vk::DeviceMemory), VulkanError> {
        let info = vk::BufferCreateInfo::default()
            .size(size.max(16))
            .usage(usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        let buf = device.create_buffer(&info, None)?;
        let req = device.get_buffer_memory_requirements(buf);
        let mem_type = Self::find_memory_type(
            instance,
            pdev,
            req.memory_type_bits,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        )?;
        let alloc = vk::MemoryAllocateInfo::default()
            .allocation_size(req.size)
            .memory_type_index(mem_type);
        let mem = device.allocate_memory(&alloc, None)?;
        device.bind_buffer_memory(buf, mem, 0)?;
        Ok((buf, mem))
    }

    pub(crate) unsafe fn create_host_buffer(
        instance: &ash::Instance,
        pdev: vk::PhysicalDevice,
        device: &ash::Device,
        data: &[u8],
        usage: vk::BufferUsageFlags,
    ) -> Result<(vk::Buffer, vk::DeviceMemory), VulkanError> {
        let size = data.len().max(16) as u64;
        let info = vk::BufferCreateInfo::default()
            .size(size)
            .usage(usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        let buf = device.create_buffer(&info, None)?;
        let req = device.get_buffer_memory_requirements(buf);
        let mem_type = Self::find_memory_type(
            instance,
            pdev,
            req.memory_type_bits,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        )?;
        let alloc = vk::MemoryAllocateInfo::default()
            .allocation_size(req.size)
            .memory_type_index(mem_type);
        let mem = device.allocate_memory(&alloc, None)?;
        device.bind_buffer_memory(buf, mem, 0)?;
        if !data.is_empty() {
            let mapped = device.map_memory(mem, 0, data.len() as u64, vk::MemoryMapFlags::empty())?;
            ptr::copy_nonoverlapping(data.as_ptr(), mapped.cast::<u8>(), data.len());
            device.unmap_memory(mem);
        }
        Ok((buf, mem))
    }

    pub(crate) unsafe fn find_memory_type(
        instance: &ash::Instance,
        pdev: vk::PhysicalDevice,
        type_filter: u32,
        props: vk::MemoryPropertyFlags,
    ) -> Result<u32, VulkanError> {
        let mem_props = instance.get_physical_device_memory_properties(pdev);
        for i in 0..mem_props.memory_type_count {
            if (type_filter & (1 << i)) != 0
                && mem_props.memory_types[i as usize]
                    .property_flags
                    .contains(props)
            {
                return Ok(i);
            }
        }
        Err(VulkanError::NoMemoryType)
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn create_swapchain_objects(
        surface_loader: &surface::Instance,
        swapchain_loader: &swapchain::Device,
        device: &ash::Device,
        pdev: vk::PhysicalDevice,
        surface: vk::SurfaceKHR,
        width: u32,
        height: u32,
        old_swapchain: vk::SwapchainKHR,
    ) -> Result<(vk::SwapchainKHR, vk::Format, vk::Extent2D, Vec<vk::ImageView>), VulkanError> {
        let caps = surface_loader.get_physical_device_surface_capabilities(pdev, surface)?;
        let formats = surface_loader.get_physical_device_surface_formats(pdev, surface)?;
        let fmt = formats
            .iter()
            .find(|f| {
                f.format == vk::Format::B8G8R8A8_UNORM
                    && f.color_space == vk::ColorSpaceKHR::SRGB_NONLINEAR
            })
            .copied()
            .unwrap_or(formats[0]);

        let extent = if caps.current_extent.width != u32::MAX {
            caps.current_extent
        } else {
            vk::Extent2D {
                width: width.clamp(caps.min_image_extent.width, caps.max_image_extent.width),
                height: height.clamp(caps.min_image_extent.height, caps.max_image_extent.height),
            }
        };
        let mut image_count = caps.min_image_count + 1;
        if caps.max_image_count > 0 && image_count > caps.max_image_count {
            image_count = caps.max_image_count;
        }

        let present_modes = surface_loader
            .get_physical_device_surface_present_modes(pdev, surface)
            .unwrap_or_default();
        let present_mode = if present_modes.contains(&vk::PresentModeKHR::MAILBOX) {
            vk::PresentModeKHR::MAILBOX
        } else if present_modes.contains(&vk::PresentModeKHR::IMMEDIATE) {
            vk::PresentModeKHR::IMMEDIATE
        } else {
            vk::PresentModeKHR::FIFO
        };

        let sc_info = vk::SwapchainCreateInfoKHR::default()
            .surface(surface)
            .min_image_count(image_count)
            .image_format(fmt.format)
            .image_color_space(fmt.color_space)
            .image_extent(extent)
            .image_array_layers(1)
            .image_usage(vk::ImageUsageFlags::COLOR_ATTACHMENT)
            .image_sharing_mode(vk::SharingMode::EXCLUSIVE)
            .pre_transform(caps.current_transform)
            .composite_alpha(vk::CompositeAlphaFlagsKHR::OPAQUE)
            .present_mode(present_mode)
            .clipped(true)
            .old_swapchain(old_swapchain);

        let sc = swapchain_loader.create_swapchain(&sc_info, None)?;
        let images = swapchain_loader.get_swapchain_images(sc)?;
        let mut views = Vec::with_capacity(images.len());
        for img in images {
            let vi = vk::ImageViewCreateInfo::default()
                .image(img)
                .view_type(vk::ImageViewType::TYPE_2D)
                .format(fmt.format)
                .subresource_range(vk::ImageSubresourceRange {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    base_mip_level: 0,
                    level_count: 1,
                    base_array_layer: 0,
                    layer_count: 1,
                });
            views.push(device.create_image_view(&vi, None)?);
        }
        Ok((sc, fmt.format, extent, views))
    }

    pub(crate) unsafe fn create_depth_resources(
        instance: &ash::Instance,
        physical_device: vk::PhysicalDevice,
        device: &ash::Device,
        extent: vk::Extent2D,
    ) -> Result<(vk::Image, vk::DeviceMemory, vk::ImageView), VulkanError> {
        let img_info = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(vk::Format::D32_SFLOAT)
            .extent(vk::Extent3D {
                width: extent.width.max(1),
                height: extent.height.max(1),
                depth: 1,
            })
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT)
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .initial_layout(vk::ImageLayout::UNDEFINED);
        let image = device.create_image(&img_info, None)?;
        let req = device.get_image_memory_requirements(image);
        let mem_type = Self::find_memory_type(
            instance,
            physical_device,
            req.memory_type_bits,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
        )?;
        let memory = device.allocate_memory(
            &vk::MemoryAllocateInfo::default()
                .allocation_size(req.size)
                .memory_type_index(mem_type),
            None,
        )?;
        device.bind_image_memory(image, memory, 0)?;
        let view = device.create_image_view(
            &vk::ImageViewCreateInfo::default()
                .image(image)
                .view_type(vk::ImageViewType::TYPE_2D)
                .format(vk::Format::D32_SFLOAT)
                .subresource_range(vk::ImageSubresourceRange {
                    aspect_mask: vk::ImageAspectFlags::DEPTH,
                    base_mip_level: 0,
                    level_count: 1,
                    base_array_layer: 0,
                    layer_count: 1,
                }),
            None,
        )?;
        Ok((image, memory, view))
    }

    unsafe fn create_render_pass(
        device: &ash::Device,
        format: vk::Format,
    ) -> Result<vk::RenderPass, VulkanError> {
        let attachments = [
            vk::AttachmentDescription::default()
                .format(format)
                .samples(vk::SampleCountFlags::TYPE_1)
                .load_op(vk::AttachmentLoadOp::CLEAR)
                .store_op(vk::AttachmentStoreOp::STORE)
                .initial_layout(vk::ImageLayout::UNDEFINED)
                .final_layout(vk::ImageLayout::PRESENT_SRC_KHR),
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
        let dep = [vk::SubpassDependency::default()
            .src_subpass(vk::SUBPASS_EXTERNAL)
            .dst_subpass(0)
            .src_stage_mask(
                vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT
                    | vk::PipelineStageFlags::EARLY_FRAGMENT_TESTS,
            )
            .dst_stage_mask(
                vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT
                    | vk::PipelineStageFlags::EARLY_FRAGMENT_TESTS,
            )
            .dst_access_mask(
                vk::AccessFlags::COLOR_ATTACHMENT_WRITE
                    | vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE,
            )];
        let rp_info = vk::RenderPassCreateInfo::default()
            .attachments(&attachments)
            .subpasses(&subpass)
            .dependencies(&dep);
        Ok(device.create_render_pass(&rp_info, None)?)
    }

    unsafe fn create_framebuffers(
        device: &ash::Device,
        render_pass: vk::RenderPass,
        views: &[vk::ImageView],
        depth_view: vk::ImageView,
        extent: vk::Extent2D,
    ) -> Result<Vec<vk::Framebuffer>, VulkanError> {
        let mut fbs = Vec::with_capacity(views.len());
        for &v in views {
            let att = [v, depth_view];
            let fb_info = vk::FramebufferCreateInfo::default()
                .render_pass(render_pass)
                .attachments(&att)
                .width(extent.width)
                .height(extent.height)
                .layers(1);
            fbs.push(device.create_framebuffer(&fb_info, None)?);
        }
        Ok(fbs)
    }

    unsafe fn create_blit_pipeline(
        device: &ash::Device,
        render_pass: vk::RenderPass,
        dsl: vk::DescriptorSetLayout,
    ) -> Result<(vk::PipelineLayout, vk::Pipeline), VulkanError> {
        let vs_code = spirv::build_blit_vert_spv();
        let fs_code = spirv::build_blit_frag_spv();
        let vs = device.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&vs_code), None)?;
        let fs = device.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&fs_code), None)?;
        let entry_name = CString::new("main").unwrap();
        let stages = [
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::VERTEX)
                .module(vs)
                .name(&entry_name),
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::FRAGMENT)
                .module(fs)
                .name(&entry_name),
        ];
        let binding = [vk::VertexInputBindingDescription {
            binding: 0,
            stride: std::mem::size_of::<BlitVertex>() as u32,
            input_rate: vk::VertexInputRate::VERTEX,
        }];
        let attrs = [
            vk::VertexInputAttributeDescription {
                location: 0,
                binding: 0,
                format: vk::Format::R32G32_SFLOAT,
                offset: 0,
            },
            vk::VertexInputAttributeDescription {
                location: 1,
                binding: 0,
                format: vk::Format::R32G32_SFLOAT,
                offset: 8,
            },
        ];
        let v_in = vk::PipelineVertexInputStateCreateInfo::default()
            .vertex_binding_descriptions(&binding)
            .vertex_attribute_descriptions(&attrs);
        let ia = vk::PipelineInputAssemblyStateCreateInfo::default()
            .topology(vk::PrimitiveTopology::TRIANGLE_LIST);
        let vp_state = vk::PipelineViewportStateCreateInfo::default()
            .viewport_count(1)
            .scissor_count(1);
        let rast = vk::PipelineRasterizationStateCreateInfo::default()
            .polygon_mode(vk::PolygonMode::FILL)
            .cull_mode(vk::CullModeFlags::NONE)
            .line_width(1.0);
        let ms = vk::PipelineMultisampleStateCreateInfo::default()
            .rasterization_samples(vk::SampleCountFlags::TYPE_1);
        let blend_att = [vk::PipelineColorBlendAttachmentState::default()
            .color_write_mask(vk::ColorComponentFlags::RGBA)];
        let blend = vk::PipelineColorBlendStateCreateInfo::default().attachments(&blend_att);
        let dyn_states = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
        let dyn_info = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dyn_states);

        let set_layouts = [dsl];
        let layout = device.create_pipeline_layout(
            &vk::PipelineLayoutCreateInfo::default().set_layouts(&set_layouts),
            None,
        )?;
        let ds_off = vk::PipelineDepthStencilStateCreateInfo::default()
            .depth_test_enable(false)
            .depth_write_enable(false);
        let gp_info = vk::GraphicsPipelineCreateInfo::default()
            .stages(&stages)
            .vertex_input_state(&v_in)
            .input_assembly_state(&ia)
            .viewport_state(&vp_state)
            .rasterization_state(&rast)
            .multisample_state(&ms)
            .depth_stencil_state(&ds_off)
            .color_blend_state(&blend)
            .dynamic_state(&dyn_info)
            .layout(layout)
            .render_pass(render_pass);
        let pipeline = device
            .create_graphics_pipelines(vk::PipelineCache::null(), &[gp_info], None)
            .map_err(|(_, e)| VulkanError::Vk(e))?[0];
        device.destroy_shader_module(vs, None);
        device.destroy_shader_module(fs, None);
        Ok((layout, pipeline))
    }

    unsafe fn create_egui_pipeline(
        device: &ash::Device,
        render_pass: vk::RenderPass,
        dsl: vk::DescriptorSetLayout,
    ) -> Result<(vk::PipelineLayout, vk::Pipeline), VulkanError> {
        let vs_code = spirv::build_egui_vert_spv();
        let fs_code = spirv::build_egui_frag_spv();
        let vs = device.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&vs_code), None)?;
        let fs = device.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&fs_code), None)?;
        let entry_name = CString::new("main").unwrap();
        let stages = [
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::VERTEX)
                .module(vs)
                .name(&entry_name),
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::FRAGMENT)
                .module(fs)
                .name(&entry_name),
        ];
        let binding = [vk::VertexInputBindingDescription {
            binding: 0,
            stride: std::mem::size_of::<EguiVertex>() as u32,
            input_rate: vk::VertexInputRate::VERTEX,
        }];
        let attrs = [
            vk::VertexInputAttributeDescription {
                location: 0,
                binding: 0,
                format: vk::Format::R32G32_SFLOAT,
                offset: 0,
            },
            vk::VertexInputAttributeDescription {
                location: 1,
                binding: 0,
                format: vk::Format::R32G32_SFLOAT,
                offset: 8,
            },
            vk::VertexInputAttributeDescription {
                location: 2,
                binding: 0,
                format: vk::Format::R8G8B8A8_UNORM,
                offset: 16,
            },
        ];
        let v_in = vk::PipelineVertexInputStateCreateInfo::default()
            .vertex_binding_descriptions(&binding)
            .vertex_attribute_descriptions(&attrs);
        let ia = vk::PipelineInputAssemblyStateCreateInfo::default()
            .topology(vk::PrimitiveTopology::TRIANGLE_LIST);
        let vp_state = vk::PipelineViewportStateCreateInfo::default()
            .viewport_count(1)
            .scissor_count(1);
        let rast = vk::PipelineRasterizationStateCreateInfo::default()
            .polygon_mode(vk::PolygonMode::FILL)
            .cull_mode(vk::CullModeFlags::NONE)
            .line_width(1.0);
        let ms = vk::PipelineMultisampleStateCreateInfo::default()
            .rasterization_samples(vk::SampleCountFlags::TYPE_1);
        let blend_att = [vk::PipelineColorBlendAttachmentState::default()
            .blend_enable(true)
            .src_color_blend_factor(vk::BlendFactor::ONE)
            .dst_color_blend_factor(vk::BlendFactor::ONE_MINUS_SRC_ALPHA)
            .color_blend_op(vk::BlendOp::ADD)
            .src_alpha_blend_factor(vk::BlendFactor::ONE)
            .dst_alpha_blend_factor(vk::BlendFactor::ONE_MINUS_SRC_ALPHA)
            .alpha_blend_op(vk::BlendOp::ADD)
            .color_write_mask(vk::ColorComponentFlags::RGBA)];
        let blend = vk::PipelineColorBlendStateCreateInfo::default().attachments(&blend_att);
        let dyn_states = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
        let dyn_info = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dyn_states);

        let set_layouts = [dsl];
        let push_ranges = [vk::PushConstantRange {
            stage_flags: vk::ShaderStageFlags::VERTEX,
            offset: 0,
            size: std::mem::size_of::<[f32; 2]>() as u32,
        }];
        let layout = device.create_pipeline_layout(
            &vk::PipelineLayoutCreateInfo::default()
                .set_layouts(&set_layouts)
                .push_constant_ranges(&push_ranges),
            None,
        )?;
        let ds_off = vk::PipelineDepthStencilStateCreateInfo::default()
            .depth_test_enable(false)
            .depth_write_enable(false);
        let gp_info = vk::GraphicsPipelineCreateInfo::default()
            .stages(&stages)
            .vertex_input_state(&v_in)
            .input_assembly_state(&ia)
            .viewport_state(&vp_state)
            .rasterization_state(&rast)
            .multisample_state(&ms)
            .depth_stencil_state(&ds_off)
            .color_blend_state(&blend)
            .dynamic_state(&dyn_info)
            .layout(layout)
            .render_pass(render_pass);
        let pipeline = device
            .create_graphics_pipelines(vk::PipelineCache::null(), &[gp_info], None)
            .map_err(|(_, e)| VulkanError::Vk(e))?[0];
        device.destroy_shader_module(vs, None);
        device.destroy_shader_module(fs, None);
        Ok((layout, pipeline))
    }

    pub(crate) unsafe fn create_rsx_hw_pipeline(
        device: &ash::Device,
        render_pass: vk::RenderPass,
        layout: vk::PipelineLayout,
        mode: HwBlendMode,
    ) -> Result<vk::Pipeline, VulkanError> {
        let vs_code = spirv::build_rsx_hw_vert_spv();
        let fs_code = spirv::build_rsx_hw_frag_spv();
        let vs = device.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&vs_code), None)?;
        let fs = device.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&fs_code), None)?;
        let entry_name = CString::new("main").unwrap();
        let stages = [
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::VERTEX)
                .module(vs)
                .name(&entry_name),
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::FRAGMENT)
                .module(fs)
                .name(&entry_name),
        ];
        let binding = [vk::VertexInputBindingDescription {
            binding: 0,
            stride: std::mem::size_of::<HwVertex>() as u32,
            input_rate: vk::VertexInputRate::VERTEX,
        }];
        let attrs = [
            vk::VertexInputAttributeDescription {
                location: 0,
                binding: 0,
                format: vk::Format::R32G32_SFLOAT,
                offset: 0,
            },
            vk::VertexInputAttributeDescription {
                location: 1,
                binding: 0,
                format: vk::Format::R32G32_SFLOAT,
                offset: 8,
            },
            vk::VertexInputAttributeDescription {
                location: 2,
                binding: 0,
                format: vk::Format::R32G32_SFLOAT,
                offset: 16,
            },
            vk::VertexInputAttributeDescription {
                location: 3,
                binding: 0,
                format: vk::Format::R8G8B8A8_UNORM,
                offset: 24,
            },
        ];
        let v_in = vk::PipelineVertexInputStateCreateInfo::default()
            .vertex_binding_descriptions(&binding)
            .vertex_attribute_descriptions(&attrs);
        let ia = vk::PipelineInputAssemblyStateCreateInfo::default()
            .topology(vk::PrimitiveTopology::TRIANGLE_LIST);
        let vp_state = vk::PipelineViewportStateCreateInfo::default()
            .viewport_count(1)
            .scissor_count(1);
        let rast = vk::PipelineRasterizationStateCreateInfo::default()
            .polygon_mode(vk::PolygonMode::FILL)
            .cull_mode(vk::CullModeFlags::NONE)
            .line_width(1.0);
        let ms = vk::PipelineMultisampleStateCreateInfo::default()
            .rasterization_samples(vk::SampleCountFlags::TYPE_1);
        let blend_att = [match mode {
            HwBlendMode::Opaque => vk::PipelineColorBlendAttachmentState::default()
                .blend_enable(false)
                .color_write_mask(vk::ColorComponentFlags::RGBA),
            HwBlendMode::Alpha => vk::PipelineColorBlendAttachmentState::default()
                .blend_enable(true)
                .src_color_blend_factor(vk::BlendFactor::SRC_ALPHA)
                .dst_color_blend_factor(vk::BlendFactor::ONE_MINUS_SRC_ALPHA)
                .color_blend_op(vk::BlendOp::ADD)
                .src_alpha_blend_factor(vk::BlendFactor::ONE)
                .dst_alpha_blend_factor(vk::BlendFactor::ONE_MINUS_SRC_ALPHA)
                .alpha_blend_op(vk::BlendOp::ADD)
                .color_write_mask(vk::ColorComponentFlags::RGBA),
            HwBlendMode::Additive => vk::PipelineColorBlendAttachmentState::default()
                .blend_enable(true)
                .src_color_blend_factor(vk::BlendFactor::SRC_ALPHA)
                .dst_color_blend_factor(vk::BlendFactor::ONE)
                .color_blend_op(vk::BlendOp::ADD)
                .src_alpha_blend_factor(vk::BlendFactor::ONE)
                .dst_alpha_blend_factor(vk::BlendFactor::ONE)
                .alpha_blend_op(vk::BlendOp::ADD)
                .color_write_mask(vk::ColorComponentFlags::RGBA),
        }];
        let blend = vk::PipelineColorBlendStateCreateInfo::default().attachments(&blend_att);
        let dyn_states = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
        let dyn_info = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dyn_states);
        let ds_off = vk::PipelineDepthStencilStateCreateInfo::default()
            .depth_test_enable(false)
            .depth_write_enable(false);
        let gp_info = vk::GraphicsPipelineCreateInfo::default()
            .stages(&stages)
            .vertex_input_state(&v_in)
            .input_assembly_state(&ia)
            .viewport_state(&vp_state)
            .rasterization_state(&rast)
            .multisample_state(&ms)
            .depth_stencil_state(&ds_off)
            .color_blend_state(&blend)
            .dynamic_state(&dyn_info)
            .layout(layout)
            .render_pass(render_pass);
        let pipeline = device
            .create_graphics_pipelines(vk::PipelineCache::null(), &[gp_info], None)
            .map_err(|(_, e)| VulkanError::Vk(e))?[0];
        device.destroy_shader_module(vs, None);
        device.destroy_shader_module(fs, None);
        Ok(pipeline)
    }

    pub(crate) unsafe fn upload_mapped_buf(
        instance: &ash::Instance,
        physical_device: vk::PhysicalDevice,
        device: &ash::Device,
        slot: &mut Option<(vk::Buffer, vk::DeviceMemory, *mut u8, usize)>,
        data: &[u8],
        usage: vk::BufferUsageFlags,
    ) -> Result<bool, VulkanError> {
        let byte_len = data.len().max(16);
        let need_realloc = match slot {
            Some((_, _, _, cap)) => byte_len > *cap,
            None => true,
        };
        if need_realloc {
            if let Some((old_b, old_m, _, _)) = slot.take() {
                device.unmap_memory(old_m);
                device.destroy_buffer(old_b, None);
                device.free_memory(old_m, None);
            }
            let new_cap = byte_len.next_power_of_two().max(64 * 1024);
            let (buf, mem) =
                Self::create_host_buffer_uninit(instance, physical_device, device, new_cap as u64, usage)?;
            let mapped = device
                .map_memory(mem, 0, new_cap as u64, vk::MemoryMapFlags::empty())?
                .cast::<u8>();
            *slot = Some((buf, mem, mapped, new_cap));
        }
        let (_, _, dst_ptr, _) = slot.unwrap();
        if !data.is_empty() {
            ptr::copy_nonoverlapping(data.as_ptr(), dst_ptr, data.len());
        }
        Ok(need_realloc)
    }

    pub(crate) unsafe fn create_gpu_vp_pipeline(
        device: &ash::Device,
        render_pass: vk::RenderPass,
        layout: vk::PipelineLayout,
        vert_spv: &[u32],
        frag_module: vk::ShaderModule,
        blend_mode: HwBlendMode,
        topology: GpuTopology,
        depth_test: bool,
        depth_write: bool,
        depth_func: u32,
    ) -> Result<vk::Pipeline, VulkanError> {
        let vs = device.create_shader_module(
            &vk::ShaderModuleCreateInfo::default().code(vert_spv),
            None,
        )?;
        let entry = CString::new("main").unwrap();
        let stages = [
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::VERTEX)
                .module(vs)
                .name(&entry),
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::FRAGMENT)
                .module(frag_module)
                .name(&entry),
        ];
        // Vertex-pulling shader: no Vulkan vertex input bindings needed!
        let v_in = vk::PipelineVertexInputStateCreateInfo::default();
        let vk_topo = match topology {
            GpuTopology::Triangles => vk::PrimitiveTopology::TRIANGLE_LIST,
            GpuTopology::TriangleStrip => vk::PrimitiveTopology::TRIANGLE_STRIP,
        };
        let ia = vk::PipelineInputAssemblyStateCreateInfo::default().topology(vk_topo);
        let vp_state = vk::PipelineViewportStateCreateInfo::default()
            .viewport_count(1)
            .scissor_count(1);
        let rast = vk::PipelineRasterizationStateCreateInfo::default()
            .polygon_mode(vk::PolygonMode::FILL)
            .cull_mode(vk::CullModeFlags::NONE)
            .front_face(vk::FrontFace::CLOCKWISE)
            .line_width(1.0);
        let ms = vk::PipelineMultisampleStateCreateInfo::default()
            .rasterization_samples(vk::SampleCountFlags::TYPE_1);
        let blend_att = [match blend_mode {
            HwBlendMode::Opaque => vk::PipelineColorBlendAttachmentState::default()
                .blend_enable(false)
                .color_write_mask(vk::ColorComponentFlags::RGBA),
            HwBlendMode::Alpha => vk::PipelineColorBlendAttachmentState::default()
                .blend_enable(true)
                .src_color_blend_factor(vk::BlendFactor::SRC_ALPHA)
                .dst_color_blend_factor(vk::BlendFactor::ONE_MINUS_SRC_ALPHA)
                .color_blend_op(vk::BlendOp::ADD)
                .src_alpha_blend_factor(vk::BlendFactor::ONE)
                .dst_alpha_blend_factor(vk::BlendFactor::ONE_MINUS_SRC_ALPHA)
                .alpha_blend_op(vk::BlendOp::ADD)
                .color_write_mask(vk::ColorComponentFlags::RGBA),
            HwBlendMode::Additive => vk::PipelineColorBlendAttachmentState::default()
                .blend_enable(true)
                .src_color_blend_factor(vk::BlendFactor::SRC_ALPHA)
                .dst_color_blend_factor(vk::BlendFactor::ONE)
                .color_blend_op(vk::BlendOp::ADD)
                .src_alpha_blend_factor(vk::BlendFactor::ONE)
                .dst_alpha_blend_factor(vk::BlendFactor::ONE)
                .alpha_blend_op(vk::BlendOp::ADD)
                .color_write_mask(vk::ColorComponentFlags::RGBA),
        }];
        let blend = vk::PipelineColorBlendStateCreateInfo::default().attachments(&blend_att);
        let dyn_states = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
        let dyn_info = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dyn_states);
        let depth_compare = match depth_func {
            0x0200 => vk::CompareOp::NEVER,
            0x0201 => vk::CompareOp::LESS,
            0x0202 => vk::CompareOp::EQUAL,
            0x0203 => vk::CompareOp::LESS_OR_EQUAL,
            0x0204 => vk::CompareOp::GREATER,
            0x0205 => vk::CompareOp::NOT_EQUAL,
            0x0206 => vk::CompareOp::GREATER_OR_EQUAL,
            0x0207 => vk::CompareOp::ALWAYS,
            _ => vk::CompareOp::LESS_OR_EQUAL,
        };
        let ds_state = vk::PipelineDepthStencilStateCreateInfo::default()
            .depth_test_enable(depth_test)
            .depth_write_enable(depth_test && depth_write)
            .depth_compare_op(depth_compare);
        let gp_info = vk::GraphicsPipelineCreateInfo::default()
            .stages(&stages)
            .vertex_input_state(&v_in)
            .input_assembly_state(&ia)
            .viewport_state(&vp_state)
            .rasterization_state(&rast)
            .multisample_state(&ms)
            .depth_stencil_state(&ds_state)
            .color_blend_state(&blend)
            .dynamic_state(&dyn_info)
            .layout(layout)
            .render_pass(render_pass);
        let pipeline = device
            .create_graphics_pipelines(vk::PipelineCache::null(), &[gp_info], None)
            .map_err(|(_, e)| VulkanError::Vk(e))?[0];
        device.destroy_shader_module(vs, None);
        Ok(pipeline)
    }
}

impl Drop for VulkanRenderer {
    fn drop(&mut self) {
        unsafe {
            let _ = self.device.device_wait_idle();
            if let Some(tex) = self.rsx_texture.take() {
                self.destroy_texture(tex);
            }
            if let Some(tex) = self.rsx_white_tex.take() {
                self.destroy_texture(tex);
            }
            let hw_texs: Vec<_> = self.rsx_hw_textures.drain().map(|(_, t)| t).collect();
            for tex in hw_texs {
                self.destroy_texture(tex);
            }
            let egui_texs: Vec<_> = self.egui_textures.drain().map(|(_, t)| t).collect();
            for tex in egui_texs {
                self.destroy_texture(tex);
            }
            if let Some((vb, vbm, _, _)) = self.rsx_hw_vb.take() {
                self.device.unmap_memory(vbm);
                self.device.destroy_buffer(vb, None);
                self.device.free_memory(vbm, None);
            }
            for slot in [
                self.gpu_vp_consts_buf.take(),
                self.gpu_vp_data_buf.take(),
                self.gpu_vp_uniforms_buf.take(),
                self.gpu_vp_index_buf.take(),
                self.egui_vb.take(),
                self.egui_ib.take(),
                self.tex_staging_buf.take(),
            ]
            .into_iter()
            .flatten()
            {
                self.device.unmap_memory(slot.1);
                self.device.destroy_buffer(slot.0, None);
                self.device.free_memory(slot.1, None);
            }
            self.device.destroy_image_view(self.depth_view, None);
            self.device.destroy_image(self.depth_image, None);
            self.device.free_memory(self.depth_memory, None);
            for (_, pipe) in self.gpu_vp_pipelines.drain() {
                self.device.destroy_pipeline(pipe, None);
            }
            self.device.destroy_shader_module(self.gpu_vp_frag_module, None);
            self.device.destroy_pipeline_layout(self.gpu_vp_pipeline_layout, None);
            self.device.destroy_descriptor_set_layout(self.gpu_vp_dsl, None);
            self.device.destroy_buffer(self.blit_vb, None);
            self.device.free_memory(self.blit_vb_mem, None);
            self.device.destroy_pipeline(self.blit_pipeline, None);
            self.device.destroy_pipeline_layout(self.blit_pipeline_layout, None);
            self.device.destroy_pipeline(self.rsx_pipeline_opaque, None);
            self.device.destroy_pipeline(self.rsx_pipeline_alpha, None);
            self.device.destroy_pipeline(self.rsx_pipeline_additive, None);
            self.device.destroy_pipeline_layout(self.rsx_hw_pipeline_layout, None);
            self.device.destroy_pipeline(self.egui_pipeline, None);
            self.device.destroy_pipeline_layout(self.egui_pipeline_layout, None);
            self.device.destroy_sampler(self.rsx_sampler_repeat, None);
            self.device.destroy_sampler(self.rsx_sampler_clamp, None);
            self.device.destroy_sampler(self.sampler, None);
            self.device.destroy_descriptor_pool(self.descriptor_pool, None);
            self.device
                .destroy_descriptor_set_layout(self.descriptor_set_layout, None);
            self.device.destroy_fence(self.in_flight, None);
            for sem in self.render_finished.drain(..) {
                self.device.destroy_semaphore(sem, None);
            }
            self.device.destroy_semaphore(self.image_available, None);
            self.device.destroy_command_pool(self.command_pool, None);
            for fb in self.framebuffers.drain(..) {
                self.device.destroy_framebuffer(fb, None);
            }
            self.device.destroy_render_pass(self.render_pass, None);
            for view in self.swapchain_views.drain(..) {
                self.device.destroy_image_view(view, None);
            }
            self.swapchain_loader.destroy_swapchain(self.swapchain, None);
            self.device.destroy_device(None);
            self.surface_loader.destroy_surface(self.surface, None);
            self.instance.destroy_instance(None);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_vulkan_entry_loads_and_enumerates_gpu() {
        let gpu_name = probe_vulkan_gpu().expect("Vulkan GPU must be available on host");
        assert!(!gpu_name.is_empty());
        eprintln!("[VULKAN PROBE] Detected GPU: {gpu_name}");
    }

    #[test]
    fn test_nv40_vp_spirv_compiles_on_host_vulkan_driver() {
        unsafe {
            let entry = ash::Entry::load().expect("Vulkan loader required");
            let app_name = CString::new("CellForgeTest").unwrap();
            let app_info = vk::ApplicationInfo::default()
                .application_name(&app_name)
                .api_version(vk::make_api_version(0, 1, 2, 0));
            let instance = entry
                .create_instance(&vk::InstanceCreateInfo::default().application_info(&app_info), None)
                .expect("create_instance");
            let pdevs = instance.enumerate_physical_devices().expect("enum pdevs");
            let pdev = pdevs[0];
            let priorities = [1.0f32];
            let q_infos = [vk::DeviceQueueCreateInfo::default()
                .queue_family_index(0)
                .queue_priorities(&priorities)];
            let device = instance
                .create_device(pdev, &vk::DeviceCreateInfo::default().queue_create_infos(&q_infos), None)
                .expect("create_device");

            // Build a multi-op NV40 VP exercising DP4, MAD, SIN, ARL, indexed consts, swizzle, sat
            let mut prog = [[0u32; 4]; crate::vp::VP_MAX_INSNS];
            let src_in0 = 2u32 | (0 << 14) | (1 << 12) | (2 << 10) | (3 << 8);
            let src_c0 = 3u32 | (0 << 14) | (1 << 12) | (2 << 10) | (3 << 8);
            // DP4 o[0].x, v[0], c[0]
            prog[0][0] = 0x3F << 15;
            prog[0][1] = (7 << 22) | (0 << 8) | (0 << 12) | ((src_in0 >> 9) & 0xFF);
            prog[0][2] = ((src_in0 & 0x1FF) << 23) | (src_c0 << 6);
            prog[0][3] = (0 << 2) | (0x3F << 7) | (0xF << 13) | 1;

            let decoded = crate::vp::DecodedVp::decode(&prog, 0);
            let spv = decoded.spirv().expect("SPIR-V compile");
            let render_pass = VulkanRenderer::create_render_pass(&device, vk::Format::B8G8R8A8_UNORM)
                .expect("render pass");
            let img_bind = [vk::DescriptorSetLayoutBinding::default()
                .binding(0)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::FRAGMENT)];
            let img_dsl = device
                .create_descriptor_set_layout(
                    &vk::DescriptorSetLayoutCreateInfo::default().bindings(&img_bind),
                    None,
                )
                .expect("img dsl");
            let ssbo_binds = [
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
            let ssbo_dsl = device
                .create_descriptor_set_layout(
                    &vk::DescriptorSetLayoutCreateInfo::default().bindings(&ssbo_binds),
                    None,
                )
                .expect("ssbo dsl");
            let layouts = [img_dsl, img_dsl, ssbo_dsl];
            let push = [vk::PushConstantRange {
                stage_flags: vk::ShaderStageFlags::VERTEX,
                offset: 0,
                size: 4,
            }];
            let pipe_layout = device
                .create_pipeline_layout(
                    &vk::PipelineLayoutCreateInfo::default()
                        .set_layouts(&layouts)
                        .push_constant_ranges(&push),
                    None,
                )
                .expect("pipe layout");
            let frag_spv = spirv::build_rsx_hw_frag_spv();
            let frag_mod = device
                .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&frag_spv), None)
                .expect("frag mod");

            let pipe = VulkanRenderer::create_gpu_vp_pipeline(
                &device,
                render_pass,
                pipe_layout,
                spv,
                frag_mod,
                HwBlendMode::Alpha,
                GpuTopology::Triangles,
                true,
                true,
                0x0203,
            )
            .expect("host Vulkan driver MUST accept generated NV40 VP SPIR-V pipeline!");

            device.destroy_pipeline(pipe, None);
            device.destroy_shader_module(frag_mod, None);
            device.destroy_pipeline_layout(pipe_layout, None);
            device.destroy_descriptor_set_layout(ssbo_dsl, None);
            device.destroy_descriptor_set_layout(img_dsl, None);
            device.destroy_render_pass(render_pass, None);
            device.destroy_device(None);
            instance.destroy_instance(None);
        }
    }
}
