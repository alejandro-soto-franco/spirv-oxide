//! Synchronous Vulkan execution of the validated bootstrap expression dialect.
//!
//! No raw modules, external pointers, asynchronous submission or unbounded
//! launches enter the safe API. The Vulkan driver remains trusted.
use ash::{Entry, vk};
use dialect_spirv::Kernel;
use spirv_device::{Grid, LOCAL_SIZE};
use std::{ffi::CStr, fmt, ptr};

/// A recoverable dispatch failure.
#[derive(Debug)]
pub enum Error {
    /// Inputs must have the same length.
    Shape,
    /// Launch exceeds representable or device limits.
    Limit,
    /// Vulkan loader is unavailable.
    Loader(String),
    /// No compatible compute device or coherent memory type.
    Unsupported,
    /// Vulkan API error.
    Vulkan(vk::Result),
}
impl From<vk::Result> for Error {
    fn from(e: vk::Result) -> Self {
        Self::Vulkan(e)
    }
}
impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}
impl std::error::Error for Error {}

/// Output and device identity from an actual synchronous dispatch.
#[derive(Debug)]
pub struct Dispatch {
    /// Result for the original, unpadded input length.
    pub values: Vec<u32>,
    /// Driver-reported physical device name.
    pub device_name: String,
}

struct InstanceOwner {
    _entry: Entry,
    instance: ash::Instance,
}
impl Drop for InstanceOwner {
    fn drop(&mut self) {
        // SAFETY: all devices owned by this instance are destroyed first.
        unsafe {
            self.instance.destroy_instance(None);
        }
    }
}
struct Context {
    owner: InstanceOwner,
    device: ash::Device,
    queue: vk::Queue,
    family: u32,
    limits: vk::PhysicalDeviceLimits,
    memory: vk::PhysicalDeviceMemoryProperties,
    name: String,
}
impl Context {
    fn new() -> Result<Self, Error> {
        // SAFETY: the loader handle is kept alive by InstanceOwner for every
        // instance/device invocation.
        let entry = unsafe { Entry::load() }.map_err(|e| Error::Loader(e.to_string()))?;
        let app = vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_1);
        let info = vk::InstanceCreateInfo::default().application_info(&app);
        // SAFETY: parameters and application-info pointer live through call.
        let instance = unsafe { entry.create_instance(&info, None)? };
        let owner = InstanceOwner {
            _entry: entry,
            instance,
        };
        // SAFETY: instance is live and no extensions are required.
        let devices = unsafe { owner.instance.enumerate_physical_devices()? };
        for physical in devices {
            // SAFETY: selected physical device comes from the instance.
            let props = unsafe { owner.instance.get_physical_device_properties(physical) };
            if props.api_version < vk::API_VERSION_1_1
                || props.limits.max_compute_work_group_invocations < LOCAL_SIZE
                || props.limits.max_compute_work_group_size[0] < LOCAL_SIZE
            {
                continue;
            }
            // SAFETY: same live physical device.
            let families = unsafe {
                owner
                    .instance
                    .get_physical_device_queue_family_properties(physical)
            };
            let Some((family, _)) = families.iter().enumerate().find(|(_, p)| {
                p.queue_count > 0 && p.queue_flags.contains(vk::QueueFlags::COMPUTE)
            }) else {
                continue;
            };
            let family = family as u32;
            let priorities = [1.0];
            let queue_infos = [vk::DeviceQueueCreateInfo::default()
                .queue_family_index(family)
                .queue_priorities(&priorities)];
            let device_info = vk::DeviceCreateInfo::default().queue_create_infos(&queue_infos);
            // SAFETY: family chosen with nonzero queues; arrays live through call.
            let device = unsafe { owner.instance.create_device(physical, &device_info, None)? };
            // SAFETY: queue zero was requested; props name is null-terminated Vulkan field.
            let (queue, memory, name) = unsafe {
                (
                    device.get_device_queue(family, 0),
                    owner
                        .instance
                        .get_physical_device_memory_properties(physical),
                    CStr::from_ptr(props.device_name.as_ptr())
                        .to_string_lossy()
                        .into_owned(),
                )
            };
            return Ok(Self {
                owner,
                device,
                queue,
                family,
                limits: props.limits,
                memory,
                name,
            });
        }
        Err(Error::Unsupported)
    }
}
impl Drop for Context {
    fn drop(&mut self) {
        // SAFETY: no external queues or children escape this context. On
        // device loss destroying the logical device remains valid.
        unsafe {
            let _ = self.device.device_wait_idle();
            self.device.destroy_device(None);
        }
        let _ = &self.owner;
    }
}
struct Buffer<'a> {
    ctx: &'a Context,
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    bytes: vk::DeviceSize,
}
impl<'a> Buffer<'a> {
    fn new(ctx: &'a Context, bytes: vk::DeviceSize) -> Result<Self, Error> {
        let info = vk::BufferCreateInfo::default()
            .size(bytes)
            .usage(vk::BufferUsageFlags::STORAGE_BUFFER)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        // SAFETY: bytes is positive, checked against device limits; parameters live through call.
        let buffer = unsafe { ctx.device.create_buffer(&info, None)? };
        let mut out = Self {
            ctx,
            buffer,
            memory: vk::DeviceMemory::null(),
            bytes,
        };
        // SAFETY: buffer belongs to ctx and remains alive.
        let req = unsafe { ctx.device.get_buffer_memory_requirements(buffer) };
        let flags = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        let index = (0..ctx.memory.memory_type_count)
            .find(|&i| {
                req.memory_type_bits & (1u32 << i) != 0
                    && ctx.memory.memory_types[i as usize]
                        .property_flags
                        .contains(flags)
            })
            .ok_or(Error::Unsupported)?;
        let alloc = vk::MemoryAllocateInfo::default()
            .allocation_size(req.size)
            .memory_type_index(index);
        // SAFETY: type is compatible with buffer and allocation meets requirements.
        out.memory = unsafe { ctx.device.allocate_memory(&alloc, None)? };
        // SAFETY: offset zero meets all alignment requirements, allocation covers buffer.
        unsafe { ctx.device.bind_buffer_memory(buffer, out.memory, 0)? };
        Ok(out)
    }
    fn write(&self, values: &[u32], padded: usize) -> Result<(), Error> {
        debug_assert_eq!(self.bytes as usize, padded * 4);
        debug_assert!(values.len() <= padded);
        // SAFETY: memory is host-visible/coherent, not mapped elsewhere, and
        // the entire requested range lies in the allocation. No dispatch yet.
        unsafe {
            let dst = self
                .ctx
                .device
                .map_memory(self.memory, 0, self.bytes, vk::MemoryMapFlags::empty())?
                .cast::<u32>();
            ptr::write_bytes(dst, 0, padded);
            ptr::copy_nonoverlapping(values.as_ptr(), dst, values.len());
            self.ctx.device.unmap_memory(self.memory);
        }
        Ok(())
    }
    fn read(&self, len: usize) -> Result<Vec<u32>, Error> {
        debug_assert!(len * 4 <= self.bytes as usize);
        let mut out = vec![0u32; len];
        // SAFETY: called after the shader-to-host barrier and queue completion.
        // Memory is coherent, requested range in allocation, and writes exactly len elements.
        unsafe {
            let src = self
                .ctx
                .device
                .map_memory(self.memory, 0, self.bytes, vk::MemoryMapFlags::empty())?
                .cast::<u32>();
            ptr::copy_nonoverlapping(src, out.as_mut_ptr(), len);
            self.ctx.device.unmap_memory(self.memory);
        }
        Ok(out)
    }
}
impl Drop for Buffer<'_> {
    fn drop(&mut self) {
        // SAFETY: the buffers never escape and the submission is completed
        // before destruction. Null handles are not freed.
        unsafe {
            self.ctx.device.destroy_buffer(self.buffer, None);
            if self.memory != vk::DeviceMemory::null() {
                self.ctx.device.free_memory(self.memory, None);
            }
        }
    }
}
struct Work<'a> {
    ctx: &'a Context,
    shader: vk::ShaderModule,
    set_layout: vk::DescriptorSetLayout,
    layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
    pool: vk::DescriptorPool,
    commands: vk::CommandPool,
}
impl<'a> Work<'a> {
    fn new(ctx: &'a Context) -> Self {
        Self {
            ctx,
            shader: vk::ShaderModule::null(),
            set_layout: vk::DescriptorSetLayout::null(),
            layout: vk::PipelineLayout::null(),
            pipeline: vk::Pipeline::null(),
            pool: vk::DescriptorPool::null(),
            commands: vk::CommandPool::null(),
        }
    }
    fn run(&mut self, kernel: &Kernel, buffers: [&Buffer<'_>; 3], grid: Grid) -> Result<(), Error> {
        let d = &self.ctx.device;
        let words = kernel.emit();
        // SAFETY: all Vulkan structures reference live local arrays; kernel is
        // a validated SSA program emitting the fixed descriptor/local-size
        // contract. Every resource is registered immediately for cleanup.
        unsafe {
            self.shader =
                d.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None)?;
            let bindings = [0, 1, 2].map(|i| {
                vk::DescriptorSetLayoutBinding::default()
                    .binding(i)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::COMPUTE)
            });
            self.set_layout = d.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings),
                None,
            )?;
            let layouts = [self.set_layout];
            self.layout = d.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default().set_layouts(&layouts),
                None,
            )?;
            let stage = vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::COMPUTE)
                .module(self.shader)
                .name(c"main");
            let ci = [vk::ComputePipelineCreateInfo::default()
                .stage(stage)
                .layout(self.layout)];
            self.pipeline = match d.create_compute_pipelines(vk::PipelineCache::null(), &ci, None) {
                Ok(p) => p[0],
                Err((partial, e)) => {
                    for p in partial {
                        if p != vk::Pipeline::null() {
                            d.destroy_pipeline(p, None);
                        }
                    }
                    return Err(e.into());
                }
            };
            let sizes = [vk::DescriptorPoolSize {
                ty: vk::DescriptorType::STORAGE_BUFFER,
                descriptor_count: 3,
            }];
            self.pool = d.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .max_sets(1)
                    .pool_sizes(&sizes),
                None,
            )?;
            let sets = d.allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(self.pool)
                    .set_layouts(&layouts),
            )?;
            let infos = buffers.map(|b| {
                [vk::DescriptorBufferInfo::default()
                    .buffer(b.buffer)
                    .offset(0)
                    .range(b.bytes)]
            });
            let writes = [0, 1, 2].map(|i| {
                vk::WriteDescriptorSet::default()
                    .dst_set(sets[0])
                    .dst_binding(i)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .buffer_info(&infos[i as usize])
            });
            d.update_descriptor_sets(&writes, &[]);
            self.commands = d.create_command_pool(
                &vk::CommandPoolCreateInfo::default().queue_family_index(self.ctx.family),
                None,
            )?;
            let cmd = d.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(self.commands)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(1),
            )?[0];
            d.begin_command_buffer(
                cmd,
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )?;
            d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.pipeline);
            d.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                self.layout,
                0,
                &sets,
                &[],
            );
            d.cmd_dispatch(cmd, grid.groups(), 1, 1);
            let barrier = [vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                .dst_access_mask(vk::AccessFlags::HOST_READ)];
            d.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::HOST,
                vk::DependencyFlags::empty(),
                &barrier,
                &[],
                &[],
            );
            d.end_command_buffer(cmd)?;
            let cmds = [cmd];
            let submit = [vk::SubmitInfo::default().command_buffers(&cmds)];
            d.queue_submit(self.ctx.queue, &submit, vk::Fence::null())?;
            d.queue_wait_idle(self.ctx.queue)?;
        }
        Ok(())
    }
}
impl Drop for Work<'_> {
    fn drop(&mut self) {
        // SAFETY: all resources belong to this context; no handles escape.
        // Ensure no pending use before destroying; device loss is recoverable
        // as an error and does not prevent destroying Vulkan objects.
        let d = &self.ctx.device;
        // SAFETY: the preceding ownership and completion invariants hold.
        unsafe {
            let _ = d.device_wait_idle();
            if self.commands != vk::CommandPool::null() {
                d.destroy_command_pool(self.commands, None);
            }
            if self.pool != vk::DescriptorPool::null() {
                d.destroy_descriptor_pool(self.pool, None);
            }
            if self.pipeline != vk::Pipeline::null() {
                d.destroy_pipeline(self.pipeline, None);
            }
            if self.layout != vk::PipelineLayout::null() {
                d.destroy_pipeline_layout(self.layout, None);
            }
            if self.set_layout != vk::DescriptorSetLayout::null() {
                d.destroy_descriptor_set_layout(self.set_layout, None);
            }
            if self.shader != vk::ShaderModule::null() {
                d.destroy_shader_module(self.shader, None);
            }
        }
    }
}

/// Execute a validated expression on two equal-length slices.
/// Empty input returns empty without touching a loader. Positive inputs are
/// rounded up to whole workgroups and all bindings padded before submission.
/// This API does not accept untrusted raw SPIR-V modules.
pub fn dispatch(kernel: &Kernel, a: &[u32], b: &[u32]) -> Result<Dispatch, Error> {
    if a.len() != b.len() {
        return Err(Error::Shape);
    }
    if a.is_empty() {
        return Ok(Dispatch {
            values: Vec::new(),
            device_name: String::new(),
        });
    }
    let grid = Grid::new(a.len()).ok_or(Error::Limit)?;
    let bytes = u64::from(grid.padded()) * 4;
    if bytes > isize::MAX as u64 {
        return Err(Error::Limit);
    }
    let ctx = Context::new()?;
    if grid.groups() > ctx.limits.max_compute_work_group_count[0]
        || bytes > u64::from(ctx.limits.max_storage_buffer_range)
        || ctx.limits.max_per_stage_descriptor_storage_buffers < 3
        || ctx.limits.max_descriptor_set_storage_buffers < 3
    {
        return Err(Error::Limit);
    }
    let a_buf = Buffer::new(&ctx, bytes)?;
    let b_buf = Buffer::new(&ctx, bytes)?;
    let out = Buffer::new(&ctx, bytes)?;
    let padded = grid.padded() as usize;
    a_buf.write(a, padded)?;
    b_buf.write(b, padded)?;
    out.write(&[], padded)?;
    let mut work = Work::new(&ctx);
    work.run(kernel, [&a_buf, &b_buf, &out], grid)?;
    let values = out.read(a.len())?;
    Ok(Dispatch {
        values,
        device_name: ctx.name.clone(),
    })
}
#[cfg(test)]
mod tests {
    use super::*;
    use dialect_spirv::Op;
    #[test]
    fn shape_and_empty_do_not_load_vulkan() {
        let k = Kernel::new(vec![Op::A]).unwrap();
        assert!(matches!(dispatch(&k, &[1], &[]), Err(Error::Shape)));
        assert!(dispatch(&k, &[], &[]).unwrap().values.is_empty());
    }
}
