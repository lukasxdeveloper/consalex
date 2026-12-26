# Vulkan Graphics

Vulkan is a low-level, cross-platform graphics and compute API. It gives the application explicit control over memory, synchronization, and command submission, which reduces driver overhead compared with older high-level APIs.

## Pipeline and shaders

A Vulkan pipeline bundles shader stages, vertex layout, rasterization state, and blending into one object. Shaders are usually written in GLSL or HLSL and compiled ahead of time into SPIR-V, a portable binary intermediate representation that the driver translates for the GPU.

## Swapchain and frames in flight

The swapchain owns the images presented to the window. Rendering records commands into command buffers, submits them to a queue, and presents the finished image. Keeping several frames in flight hides latency, but every frame needs its own synchronization primitives such as semaphores and fences.

## Engines and tooling

Game engines built on Vulkan often add a shader hot-reload watcher, an asset pipeline, and a frame profiler. Local documentation for these tools is a good candidate for a searchable knowledge base, because build errors and API notes are easier to find with ranked full-text search.
