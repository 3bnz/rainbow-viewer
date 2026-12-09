// wgpu renderer for the 3D view: depth-peeled transparency with optional MSAA, drawn through an egui paint callback.
//
// Per frame, `prepare` (which gets a command encoder) renders the peel layers offscreen and composites each one
// *under* the accumulated layers; `paint` (inside egui's render pass) then resolves the accumulator onto the
// window. All GPU state lives in `Renderer`, stored in egui-wgpu's callback resources.

use eframe::egui;
use eframe::egui_wgpu::{self, wgpu, wgpu::util::DeviceExt};

pub const AXIS_WIDTH: f32 = 4.0; // axis line width in screen pixels
pub const MESH_WIDTH: f32 = 1.0; // wireframe edge width in screen pixels (half drawn by each of the two faces sharing an edge)

const COLOR: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;
const DEPTH: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;
// Depth as color, where depth textures can't be read: the 32 bits packed into RGBA8 (always renderable, exact).
const DEPTH_COPY: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;
const MSAA_SAMPLES: u32 = 4; // the only multisample count WebGPU guarantees

// Scene uniforms; layout matches `Scene` in scene.wgsl.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Uniforms {
    pub mvp: [f32; 16],
    pub lab: [[f32; 4]; 6],
    pub light: [f32; 3],
    pub shadow: f32,
    pub viewport: [f32; 2],
    pub alpha: f32,
    pub mesh: f32,
    pub axis: f32,
    pub axis_fade: [f32; 3], // opacity of the X, Y and Z axis lines (0 = not drawn)
}

// `Params` in composite.wgsl.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Params {
    origin: [i32; 2],
    srgb_target: u32,
    _pad: u32,
}

// Pipelines for one sample count (index 0: single-sampled, 1: MSAA).
struct Pipelines {
    scene_layout: wgpu::BindGroupLayout,
    copy_layout: wgpu::BindGroupLayout,
    model: wgpu::RenderPipeline,
    axis: wgpu::RenderPipeline,
    copy: wgpu::RenderPipeline,    // layer -> accumulator, "under"
    resolve: wgpu::RenderPipeline, // accumulator -> egui framebuffer, "over"
}

// Offscreen targets for one (width, height, msaa).
struct Targets {
    key: (u32, u32, bool),
    layer: wgpu::TextureView,
    accum: wgpu::TextureView,
    depth: [wgpu::TextureView; 2], // ping-pong: layer i renders into depth[i % 2] and peels against the other
    depth_copy: Option<[wgpu::TextureView; 2]>, // the same depths as color, read instead of `depth` (see Renderer::depth_copy)
    scene: [wgpu::BindGroup; 3], // first layer, then peeling against depth[1] / depth[0]
    copy: wgpu::BindGroup,
    resolve: wgpu::BindGroup,
}

pub struct Renderer {
    pipelines: [Pipelines; 2],
    uniforms: wgpu::Buffer,
    peel_flags: [wgpu::Buffer; 2], // 0 and 1, the scene's `peel` uniform
    copy_params: wgpu::Buffer,     // 1:1 copy
    resolve_params: wgpu::Buffer,
    vertices: wgpu::Buffer,
    vertex_count: u32,
    axes: wgpu::Buffer,
    targets: Option<Targets>,
    srgb_target: bool,
    // wgpu's GL backend (also WebGL2) can't read depth textures in shaders: layers also write their depth, bit-packed,
    // to an RGBA8 color target, which the next layer reads.
    depth_copy: bool,
    pub msaa_supported: bool,
    drawn: bool, // whether the last prepare rendered anything (paint skips otherwise)
}

// Device request: egui's defaults plus depth-clip control (unclipped depth for the "infinite" axes) when available.
pub fn wgpu_options() -> egui_wgpu::WgpuConfiguration {
    let mut setup = egui_wgpu::WgpuSetupCreateNew::without_display_handle();
    let base = setup.device_descriptor.clone();
    setup.device_descriptor = std::sync::Arc::new(move |adapter| {
        let mut desc = base(adapter);
        desc.required_features |= adapter.features() & wgpu::Features::DEPTH_CLIP_CONTROL;
        desc
    });
    egui_wgpu::WgpuConfiguration {
        wgpu_setup: egui_wgpu::WgpuSetup::CreateNew(setup),
        ..eframe::NativeOptions::default().wgpu_options
    }
}

fn shader_source(template: &str, msaa: bool, depth_copy: bool) -> String {
    let (depth, color, si_arg, si, samples) = if msaa {
        (
            "texture_depth_multisampled_2d",
            "texture_multisampled_2d<f32>",
            ", @builtin(sample_index) si: u32",
            "si",
            "4",
        )
    } else {
        ("texture_depth_2d", "texture_2d<f32>", "", "0", "1")
    };
    let (depth, z_out, z_set, z_unpack) = if depth_copy {
        (
            "texture_2d<f32>",
            "@location(1) z: vec4<f32>,",
            "out.z = pack_depth(z);",
            "unpack_depth",
        )
    } else {
        (depth, "", "", "")
    };
    template
        .replace("$Z_OUT", z_out)
        .replace("$Z_SET", z_set)
        .replace("$Z_UNPACK", z_unpack)
        .replace("$DEPTH", depth)
        .replace("$COLOR", color)
        .replace("$SI_ARG", si_arg)
        .replace("$SI", si)
        .replace("$SAMPLES", samples)
}

fn uniform_entry(binding: u32, visibility: wgpu::ShaderStages) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn texture_entry(
    binding: u32,
    sample_type: wgpu::TextureSampleType,
    multisampled: bool,
) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Texture {
            sample_type,
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled,
        },
        count: None,
    }
}

fn pipelines(
    device: &wgpu::Device,
    msaa: bool,
    depth_copy: bool,
    target_format: wgpu::TextureFormat,
) -> Pipelines {
    let samples = if msaa { MSAA_SAMPLES } else { 1 };
    let scene_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("scene"),
        source: wgpu::ShaderSource::Wgsl(
            shader_source(include_str!("scene.wgsl"), msaa, depth_copy).into(),
        ),
    });
    let composite_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("composite"),
        source: wgpu::ShaderSource::Wgsl(
            shader_source(include_str!("composite.wgsl"), msaa, false).into(),
        ),
    });
    let scene_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("scene"),
        entries: &[
            uniform_entry(0, wgpu::ShaderStages::VERTEX_FRAGMENT),
            texture_entry(
                1,
                if depth_copy {
                    wgpu::TextureSampleType::Float { filterable: false }
                } else {
                    wgpu::TextureSampleType::Depth
                },
                msaa,
            ),
            uniform_entry(2, wgpu::ShaderStages::FRAGMENT),
        ],
    });
    let copy_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("composite"),
        entries: &[
            texture_entry(
                0,
                wgpu::TextureSampleType::Float { filterable: false },
                msaa,
            ),
            uniform_entry(1, wgpu::ShaderStages::FRAGMENT),
        ],
    });
    let layout = |bgl: &wgpu::BindGroupLayout| {
        device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: &[Some(bgl)],
            immediate_size: 0,
        })
    };
    let scene_pipeline_layout = layout(&scene_layout);
    let copy_pipeline_layout = layout(&copy_layout);

    let unclipped = device
        .features()
        .contains(wgpu::Features::DEPTH_CLIP_CONTROL);
    let constants = [("CLIP_FAR", if unclipped { 0.0 } else { 1.0 })];
    let multisample = wgpu::MultisampleState {
        count: samples,
        ..Default::default()
    };
    let depth_stencil = Some(wgpu::DepthStencilState {
        format: DEPTH,
        depth_write_enabled: Some(true),
        // LessEqual: fragments clamped to the far plane (depth 1) still pass against the cleared depth.
        depth_compare: Some(wgpu::CompareFunction::LessEqual),
        stencil: Default::default(),
        bias: Default::default(),
    });
    let scene_fragment = wgpu::FragmentState {
        module: &scene_module,
        entry_point: Some("fs_scene"),
        compilation_options: wgpu::PipelineCompilationOptions {
            constants: &constants,
            ..Default::default()
        },
        targets: &[
            Some(wgpu::ColorTargetState {
                format: COLOR,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            }),
            depth_copy.then_some(wgpu::ColorTargetState {
                format: DEPTH_COPY,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            }),
        ][..1 + depth_copy as usize],
    };
    let f32x3 = |offset, location| wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Float32x3,
        offset,
        shader_location: location,
    };
    let scene_pipeline = |label, entry, buffer: wgpu::VertexBufferLayout| {
        device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some(label),
            layout: Some(&scene_pipeline_layout),
            vertex: wgpu::VertexState {
                module: &scene_module,
                entry_point: Some(entry),
                compilation_options: wgpu::PipelineCompilationOptions {
                    constants: &constants,
                    ..Default::default()
                },
                buffers: &[Some(buffer)],
            },
            primitive: wgpu::PrimitiveState {
                unclipped_depth: unclipped,
                ..Default::default()
            },
            depth_stencil: depth_stencil.clone(),
            multisample,
            fragment: Some(scene_fragment.clone()),
            multiview_mask: None,
            cache: None,
        })
    };
    // Model: position and normal per vertex. Axes: one instance per axis with both ends and the color.
    let model_attributes = [f32x3(0, 0), f32x3(12, 1)];
    let model = scene_pipeline(
        "model",
        "vs_model",
        wgpu::VertexBufferLayout {
            array_stride: 24,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &model_attributes,
        },
    );
    let axis_attributes = [f32x3(0, 0), f32x3(12, 1), f32x3(24, 2)];
    let axis = scene_pipeline(
        "axis",
        "vs_axis",
        wgpu::VertexBufferLayout {
            array_stride: 36,
            step_mode: wgpu::VertexStepMode::Instance,
            attributes: &axis_attributes,
        },
    );

    let composite_pipeline = |label, entry, format, samples, blend| {
        device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some(label),
            layout: Some(&copy_pipeline_layout),
            vertex: wgpu::VertexState {
                module: &composite_module,
                entry_point: Some("vs_full"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            primitive: Default::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState {
                count: samples,
                ..Default::default()
            },
            fragment: Some(wgpu::FragmentState {
                module: &composite_module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend: Some(blend),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        })
    };
    let premultiplied = |src, dst| {
        let c = wgpu::BlendComponent {
            src_factor: src,
            dst_factor: dst,
            operation: wgpu::BlendOperation::Add,
        };
        wgpu::BlendState { color: c, alpha: c }
    };
    use wgpu::BlendFactor::{One, OneMinusDstAlpha, OneMinusSrcAlpha};
    // "under": acc += (1 - acc.a) * layer.
    let copy = composite_pipeline(
        "under",
        "fs_copy",
        COLOR,
        samples,
        premultiplied(OneMinusDstAlpha, One),
    );
    // egui's render pass is single-sampled (NativeOptions::multisampling is left at 0).
    let resolve = composite_pipeline(
        "resolve",
        "fs_resolve",
        target_format,
        1,
        premultiplied(One, OneMinusSrcAlpha),
    );
    Pipelines {
        scene_layout,
        copy_layout,
        model,
        axis,
        copy,
        resolve,
    }
}

impl Renderer {
    pub fn new(rs: &egui_wgpu::RenderState, vertices: &[f32], axes: &[f32]) -> Self {
        let device = &rs.device;
        let depth_copy = rs.adapter.get_info().backend == wgpu::Backend::Gl;
        // MSAA needs per-sample shading; the depth-copy path is single-sampled only.
        let msaa_supported = !depth_copy
            && rs
                .adapter
                .get_downlevel_capabilities()
                .flags
                .contains(wgpu::DownlevelFlags::MULTISAMPLED_SHADING);
        let uniform = |label, contents: &[u8]| {
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(label),
                contents,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            })
        };
        let flag = |v: u32| uniform("peel flag", bytemuck::cast_slice(&[v, 0, 0, 0]));
        let mut renderer = Renderer {
            // MSAA pipelines are only built where per-sample shading works (not on the GL fallback).
            pipelines: [
                pipelines(device, false, depth_copy, rs.target_format),
                pipelines(device, msaa_supported, depth_copy, rs.target_format),
            ],
            uniforms: uniform("scene", bytemuck::bytes_of(&Uniforms::zeroed())),
            peel_flags: [flag(0), flag(1)],
            copy_params: uniform("copy params", bytemuck::bytes_of(&Params::zeroed())),
            resolve_params: uniform("resolve params", bytemuck::bytes_of(&Params::zeroed())),
            vertices: device.create_buffer(&wgpu::BufferDescriptor {
                label: None,
                size: 4,
                usage: wgpu::BufferUsages::VERTEX,
                mapped_at_creation: false,
            }),
            vertex_count: 0,
            axes: device.create_buffer(&wgpu::BufferDescriptor {
                label: None,
                size: 4,
                usage: wgpu::BufferUsages::VERTEX,
                mapped_at_creation: false,
            }),
            targets: None,
            srgb_target: rs.target_format.is_srgb(),
            depth_copy,
            msaa_supported,
            drawn: false,
        };
        renderer.upload(device, vertices, axes);
        renderer
    }

    // Replace the model (position + normal per vertex, unindexed triangles) and the axis instances.
    pub fn upload(&mut self, device: &wgpu::Device, vertices: &[f32], axes: &[f32]) {
        let buffer = |label, data: &[f32]| {
            // Never empty: zero-sized buffers can't be bound.
            let data = if data.is_empty() { &[0.0; 4][..] } else { data };
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(label),
                contents: bytemuck::cast_slice(data),
                usage: wgpu::BufferUsages::VERTEX,
            })
        };
        self.vertices = buffer("model", vertices);
        self.vertex_count = (vertices.len() / 6) as u32;
        self.axes = buffer("axes", axes);
    }

    fn targets(&mut self, device: &wgpu::Device, key: (u32, u32, bool)) -> &Targets {
        if self.targets.as_ref().is_none_or(|t| t.key != key) {
            let (w, h, msaa) = key;
            let p = &self.pipelines[msaa as usize];
            let view = |label, format, usage| {
                device
                    .create_texture(&wgpu::TextureDescriptor {
                        label: Some(label),
                        size: wgpu::Extent3d {
                            width: w,
                            height: h,
                            depth_or_array_layers: 1,
                        },
                        mip_level_count: 1,
                        sample_count: if msaa { MSAA_SAMPLES } else { 1 },
                        dimension: wgpu::TextureDimension::D2,
                        format,
                        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | usage,
                        view_formats: &[],
                    })
                    .create_view(&Default::default())
            };
            let binding = wgpu::TextureUsages::TEXTURE_BINDING;
            let (layer, accum) = (view("layer", COLOR, binding), view("accum", COLOR, binding));
            let depth = [
                view("depth 0", DEPTH, binding),
                view("depth 1", DEPTH, binding),
            ];
            let depth_copy = self.depth_copy.then(|| {
                [
                    view("depth copy 0", DEPTH_COPY, binding),
                    view("depth copy 1", DEPTH_COPY, binding),
                ]
            });
            let prev = depth_copy.as_ref().unwrap_or(&depth);
            let bind = |layout, entries: &[wgpu::BindGroupEntry]| {
                device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: None,
                    layout,
                    entries,
                })
            };
            let scene = |prev: &wgpu::TextureView, flag: &wgpu::Buffer| {
                bind(
                    &p.scene_layout,
                    &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: self.uniforms.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: wgpu::BindingResource::TextureView(prev),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: flag.as_entire_binding(),
                        },
                    ],
                )
            };
            let composite = |src: &wgpu::TextureView, params: &wgpu::Buffer| {
                bind(
                    &p.copy_layout,
                    &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: wgpu::BindingResource::TextureView(src),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: params.as_entire_binding(),
                        },
                    ],
                )
            };
            self.targets = Some(Targets {
                key,
                scene: [
                    scene(&prev[1], &self.peel_flags[0]),
                    scene(&prev[1], &self.peel_flags[1]),
                    scene(&prev[0], &self.peel_flags[1]),
                ],
                copy: composite(&layer, &self.copy_params),
                resolve: composite(&accum, &self.resolve_params),
                layer,
                accum,
                depth,
                depth_copy,
            });
        }
        self.targets.as_ref().unwrap()
    }
}

// One frame of the 3D view, handed to egui as a paint callback.
pub struct Frame {
    pub rect: egui::Rect,
    pub uniforms: Uniforms, // viewport, mesh and axis widths are filled in per target size
    pub msaa: bool,
    pub peels: u32,
    pub show_axes: bool,
    pub show_mesh: bool,
}

impl egui_wgpu::CallbackTrait for Frame {
    fn prepare(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        screen: &egui_wgpu::ScreenDescriptor,
        encoder: &mut wgpu::CommandEncoder,
        resources: &mut egui_wgpu::CallbackResources,
    ) -> Vec<wgpu::CommandBuffer> {
        let r: &mut Renderer = resources.get_mut().unwrap();
        let vp = egui::epaint::ViewportInPixels::from_points(
            &self.rect,
            screen.pixels_per_point,
            screen.size_in_pixels,
        );
        r.drawn = vp.width_px > 0 && vp.height_px > 0;
        if !r.drawn {
            return Vec::new();
        }
        let msaa = self.msaa && r.msaa_supported;
        let (w, h) = (vp.width_px as u32, vp.height_px as u32);
        let uniforms = Uniforms {
            viewport: [w as f32, h as f32],
            mesh: if self.show_mesh {
                MESH_WIDTH / 2.0
            } else {
                0.0
            },
            axis: AXIS_WIDTH / 2.0,
            ..self.uniforms
        };
        queue.write_buffer(&r.uniforms, 0, bytemuck::bytes_of(&uniforms));
        let params = Params {
            origin: [vp.left_px, vp.top_px],
            srgb_target: r.srgb_target as u32,
            _pad: 0,
        };
        queue.write_buffer(&r.resolve_params, 0, bytemuck::bytes_of(&params));

        r.targets(device, (w, h, msaa));
        let r = &*r;
        let t = r.targets.as_ref().unwrap();
        let p = &r.pipelines[msaa as usize];
        let color = |view, load| wgpu::RenderPassColorAttachment {
            view,
            depth_slice: None,
            resolve_target: None,
            ops: wgpu::Operations {
                load,
                store: wgpu::StoreOp::Store,
            },
        };
        let clear = wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT);
        // Depth 1.0 (0x3F800000) packed as in scene.wgsl's pack_depth: bytes 00 00 80 3F.
        const FAR_PACKED: wgpu::LoadOp<wgpu::Color> = wgpu::LoadOp::Clear(wgpu::Color {
            r: 0.0,
            g: 0.0,
            b: 128.0 / 255.0,
            a: 63.0 / 255.0,
        });
        // The accumulator starts empty; the first copy pass clears it.
        // Front-to-back depth peeling: layer i renders the nearest surface strictly behind layer i-1 (whose depth
        // is in depth[(i+1) % 2]), then composites it *under* the accumulated layers.
        for i in 0..self.peels as usize {
            {
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("peel"),
                    color_attachments: &[
                        Some(color(&t.layer, clear)),
                        t.depth_copy.as_ref().map(|d| color(&d[i % 2], FAR_PACKED)),
                    ][..1 + t.depth_copy.is_some() as usize],
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                        view: &t.depth[i % 2],
                        depth_ops: Some(wgpu::Operations {
                            load: wgpu::LoadOp::Clear(1.0),
                            store: wgpu::StoreOp::Store,
                        }),
                        stencil_ops: None,
                    }),
                    ..Default::default()
                });
                pass.set_bind_group(0, &t.scene[if i == 0 { 0 } else { 1 + i % 2 }], &[]);
                pass.set_pipeline(&p.model);
                pass.set_vertex_buffer(0, r.vertices.slice(..));
                pass.draw(0..r.vertex_count, 0..1);
                if self.show_axes {
                    pass.set_pipeline(&p.axis);
                    pass.set_vertex_buffer(0, r.axes.slice(..));
                    pass.draw(0..6, 0..3);
                }
            }
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("under"),
                color_attachments: &[Some(color(
                    &t.accum,
                    if i == 0 { clear } else { wgpu::LoadOp::Load },
                ))],
                ..Default::default()
            });
            pass.set_pipeline(&p.copy);
            pass.set_bind_group(0, &t.copy, &[]);
            pass.draw(0..3, 0..1);
        }
        if self.peels == 0 {
            encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("clear"),
                color_attachments: &[Some(color(&t.accum, clear))],
                ..Default::default()
            });
        }
        Vec::new()
    }

    // Resolve (average the samples of premultiplied color) and composite with premultiplied
    // "over" onto egui's framebuffer (the clear color: black in dark mode, white in light mode).
    fn paint(
        &self,
        _info: egui::PaintCallbackInfo,
        pass: &mut wgpu::RenderPass<'static>,
        resources: &egui_wgpu::CallbackResources,
    ) {
        let r: &Renderer = resources.get().unwrap();
        let Some(t) = r.targets.as_ref().filter(|_| r.drawn) else {
            return;
        };
        pass.set_pipeline(&r.pipelines[t.key.2 as usize].resolve);
        pass.set_bind_group(0, &t.resolve, &[]);
        pass.draw(0..3, 0..1);
    }
}

use bytemuck::Zeroable as _;
