# TODO - WinGUI 2.x (branch 2.0-WinGUI)

Working list, top to bottom. Commit + push after each completed step.

## 1. Compact UI redesign

- [x] Platform row
  - [x] CUDA version selector - shown when the CUDA backend is selected
        (PTX era: Auto / CUDA 10.1+ / 6.0-10.0 / 5.0-5.5, maps onto the
        CudaBackend PTX ladder rungs)
  - [x] ROCm selector - shown when the ROCm backend is selected
        (agent list from rocmBackend::enumerate())
  - [x] row stays as it was for OpenCL / Vulkan
- [x] Device dropdown (unchanged position)
- [x] Test backend radios: OpenCL / CUDA / ROCm / Vulkan
- [x] Replace "Lazy chunking" with "Simultaneous chunks"
  - [x] selectable control; enables a dropdown to pick X chunks from the
        available CPU cores
  - [x] warning when X > 4: "may cause stability issues, or even crash
        your system"
- [x] Chunk size dropdown: steps of *2 upwards, up to half of the GPU's VRAM
      (list rebuilt when the device changes)
- [x] Two run buttons: "Run Test" and "Stress Test"
      (Stress Test button present, activated by item 4)

## 2. Chunk grid ("sectors") underneath the controls

- [x] scales with the window size (cells resize, redraw on WM_SIZE)

## 3. Log underneath the grid

- [x] on success: bold green "Test has completed successfully without issues"
      (RichEdit when available, plain EDIT fallback)
- [x] on failure (any chunk failed): bold red "Test has completed with ERRORS"
- [x] when the log window is hidden: pop it up when the test finishes, and
      show the finished/failed result in the bottom status bar
- [x] "Log to file" checkbox, UNCHECKED by default - no log files are created
      while it is unchecked (verified: no file appears after a run-less start)

## 4. Stress Test - memory stresser (~80% GPU utilization, like memtest_vulkan)

- [x] OpenCL backend
- [x] CUDA backend
- [x] ROCm backend
- [x] Vulkan backend
- [x] wired to the "Stress Test" button, runs until Stop, same grid/log

  Implementation: a `stress` flag on every backend's run()/RunBench1(). In
  stress mode the fill + readback + CRC sweep cycles continuously over all
  chunks until the observer (Stop button) requests a stop - no warmup, no
  timing events, one untimed fill per chunk per pass, so the GPU carries
  memory load nearly all the time (the host CRC/scan between passes is the
  only gap, same duty cycle memtest_vulkan has). Passing chunks stay quiet
  in the log; failures print their chunk line; every completed pass prints
  a "Stress pass N: X chunk(s) verified, Y error(s)" summary. The grid
  updates per chunk like in the normal test. ROCm/Vulkan cache the chunk
  buffers of the first pass and re-use them (no re-allocation, allocation
  warnings print once). A stopped stress run returns FAILED when it found
  chunk errors, otherwise "stopped".

## 5. Memory address space / VRAM stick diagnostics (investigate + implement
     what the hardware/driver exposes)

- [x] per-chunk address space information in the log (device address range
      of each chunk, per backend where available)
- [x] cluster failing chunks by address range - hint at which VRAM region /
      stick is failing (or passing)
- [x] investigate per-VRAM-module information (hwinfo-style per-module temps
      on GDDR6/7 cards, NVML memory temps, ROCm agent info, Vulkan) and
      include it where a backend provides it

  Implementation: shared `include/FailCluster.hpp` merges overlapping/touching
  failing ranges and prints the clusters with a hint (errors in one region ->
  that part of the VRAM; errors spread over all regions -> failing
  stick/channel, memory being interleaved across the channels, or heat/driver).
  CUDA: optional `cuMemGetAddressRange` (`_v2` export first) gives every chunk
  its device address range; chunk lines carry `addr:0x...`, failing chunks are
  clustered by address. Also logs memory clock + bus width (device attributes
  36/37) and NVML diagnostics from nvml.dll at start and end (GPU die temp,
  memory throttle threshold; `nvmlDeviceGetTemperatureV` first, old export as
  fallback; fully optional). ROCm: optional `hipPointerGetAttribute`
  (RANGE_START_ADDR=11 / RANGE_SIZE=12, explicitly numbered since the API was
  introduced) fills the same lines + clustering; skipped the memory clock/bus
  width because `hipDeviceAttribute_t` is auto-numbered and shifts across ROCm
  versions (and `hipDeviceProp_t` is layout-unstable, already documented).
  Vulkan: memory heaps + types logged (sizes/flags from the already-queried
  memory properties); `VK_KHR_buffer_device_address` enabled when present and
  `vkGetBufferDeviceAddress` resolved per device -> per-buffer GPU addresses
  on chunk lines and in clustering; drivers that advertise the extension
  without dispatching it (seen on llvmpipe) fall back to MB-offset clustering.
  OpenCL: no device address API in the spec -> MB-range clustering only.
  Per-VRAM-module sensors (hwinfo-style per GDDR module temps): no public API
  exists on any of the four vendors' userspace stacks (NVIDIA exposes die temp
  + memory throttle threshold via NVML, not per-module; AMD/Intel expose agent
  info without module granularity; Vulkan has no memory sensors at all), so
  that part stays a driver-internal/firmware question - noted, nothing to
  implement.
## Round 2 feedback on the 2.9 pre-release

- [x] Dead space under the chunk size row: the grid top was a fixed
      GRID_TOP 168 that assumed the red warning row was always there.
      New dynamic g_gridTop (146 without the warning, 166 with), set by
      layoutBottom() and re-run from updateSimulWarning(), so the grid
      hugs the chunk row and shifts with the warning.
- [x] Thin window: WINDOW_W 780 -> 560, CLIENT_MIN_W 764 -> 544; run and
      stress buttons moved into the device/platform rows as a right-edge
      column (layoutTop), PTX selector fills the backend row.
- [x] Platform dropdown shows only the driver: the OpenCL entries are the
      CL_PLATFORM_VERSION string with the build parentheses stripped
      ("OpenCL 2.1 AMD-APP 3679"), device names stay in the device dropdown.
- [x] Log starts visible: g_logVisible true from startup, button reads
      "Log - hide"; WM_APP_DONE still pops it up if it was hidden.
- [x] Log autoscroll really sticks: EM_SCROLLCARET alone is a no-op on
      some RichEdit versions, so scrollLogToEnd() parks the caret with
      EM_SETSEL(-1, -1) and forces WM_VSCROLL SB_BOTTOM as well; used by
      appendLogGui, appendLogStyled and setLogVisible.
- [x] Cores dropdown scrolls: WS_VSCROLL added to the simultaneous-chunks
      combo, so all-core machines reach every entry.
- [x] OpenCL pre-allocation headroom: AllocBuffers() no longer claims the
      whole VRAM (old loop filled globalMem/(chunk-1) buffers); it reserves
      total/16 (min 128 MB) like the CUDA/ROCm backends, logs the
      total/headroom/fill figures, and the GUI grid uses the same fill
      model. 512 MB chunks on a 24 GB card now fill 23040 MB, not 24576.
- [x] Chunk sizes above CL_DEVICE_MAX_MEM_ALLOC_SIZE: RunBench1() clamps
      the chunk to the device maximum and logs it instead of failing with
      CL_INVALID_BUFFER_SIZE; the GUI chunk dropdown no longer offers
      sizes above the selected OpenCL device's max buffer size.

## Round 3 feedback: chunk map space + fit

- [x] Unloaded chunk map left a big empty area: the grid rect kept the
      full height with only the centred hint line in it. layoutBottom()
      now collapses the grid to a slim GRID_PLACEHOLDER_H strip while
      g_chunkStates is empty and hands the freed height to the log window;
      rebuildGrid() re-runs layoutBottom() so the split adapts the moment
      a device is picked. With the log hidden the strip fills the area and
      the centred hint reads as an empty panel.
- [x] Chunk map incorrectly fitted / sectors in the wrong place: drawGrid()
      placed the blocks in absolute client coordinates while WM_PAINT hands
      it a double-buffer bitmap whose origin is the grid rect's top-left,
      so everything landed offset by the grid position and got clipped.
      drawGrid()/drawLegend() now work in bitmap-local coordinates; the
      block map is additionally centred vertically (gridOffsetY()) inside
      the space under the legend so a short map (few large chunks) does not
      hug the top edge, and the click hit-test follows the same offset.

## Round 4 feedback: big chunks crash, 3+ worker tail, Vulkan speed

- [x] Chunk sizes above 2048 MB crash the app (24 GB RX 7900 XTX):
      "unsigned long" is 32 bit on Windows, so `chunkSize * 2^20`
      overflowed to zero at 4096 MB chunks - the GUI chunk map came back
      empty (rebuildGrid) and the run died with a divide by zero in
      OclEngine::AllocBuffers (fillMem / mSIZE with mSIZE == 0). All size
      math in OclEngine (RunBench1, AllocBuffers, plannedChunkCount) and
      the GUI grid count is now 64 bit, with a zero-size guard in
      AllocBuffers. CUDA/ROCm/Vulkan were already 64 bit.
- [x] CRC check was dead in the OpenCL engine: the per-chunk CRC hashed
      the HOST reference buffer instead of the readback, so it always
      matched. It now hashes the readback like the other backends.
- [x] CHUNK_DONE notification reported the MB range one chunk earlier
      than CHUNK_STARTED (startMB = memStart - size underflowed for chunk
      0); both now report the same range.
- [x] Simultaneous chunks over 2 misbehaving (2 cores fine, 3+ crawling
      on the last chunks): OpenCL, CUDA and Vulkan ran workers over fixed
      contiguous ranges - a worker that drew slow chunks stranded the tail
      of its range. All three now pull chunks from a shared atomic counter
      like the ROCm backend, so the load stays balanced to the last chunk
      (stress mode resets the counter per pass).
- [~] Vulkan very slow to start allocating + only 37-38 GB/s:
      - device order: discrete GPUs now rank above integrated ones, so a
        machine with iGPU + dGPU defaults to the dGPU (an iGPU fill lands
        at roughly 37-38 GB/s on DDR5 - the likely explanation if the GUI
        defaulted to it);
      - a small warmup dispatch right after setup absorbs the driver's
        first-dispatch shader compilation (seconds on some drivers), so
        the first chunk starts promptly instead of looking stuck;
      - the chunk memory type line ("device-local" vs "SYSTEM memory")
        and the host-clock cross check stay as the diagnostics; waiting
        for the user's log to confirm which of these applies.

## Round 5 feedback: over-allocating VRAM

- [x] Over-allocating VRAM (tail crawl with 3+ cores; ROCm filling all
      free memory with 2 cores + 2048 MB chunks on the 7900 XTX): the
      fill budgets claimed too much of the card, the WDDM driver then
      evicted and paged the chunks around. New common rule
      (VramPolicy.hpp): headroom = total/8, minimum 256 MB (was
      total/16, minimum 128 MB), budgeted over the free VRAM where the
      backend can query it -
      - ROCm/CUDA: budget = free - headroom (were free - total/16);
        ROCm's enumerate() already queried hipMemGetInfo per device and
        threw the free bytes away, they now ride along in
        BackendDeviceInfo.freeMem;
      - OpenCL/Vulkan: no free-memory API exists, budget = total -
        headroom (Vulkan used to claim the whole heap), and both log
        the reserved headroom and the fill target;
      - the (chunkBytes - 1) planning trick could claim one chunk more
        than fits (the last allocation then failed with a "Problem !!!"
        line): backends and GUI map plan whole chunks only now.
- [x] GUI chunk map plans over the free VRAM when the device reports it
      (ROCm), so the map shows what the run will actually allocate
      instead of the whole card.

## Round 6 feedback: 3+ cores still crawl on the last chunks (8/9 GB/s)

- [x] Per-chunk memory telemetry: every chunk line carries the free host
      RAM (and the free VRAM on CUDA/ROCm); a SLOW CHUNK diagnostic line
      (chunk speed below a quarter of the best so far, three per run)
      adds the split between GPU fill time and the whole chunk window.
      The next log from a slow run pins the tail as budget
      over-allocation (free VRAM collapsing), paged-out buffers (free
      RAM collapsing) or clock throttle (both figures fine, fill time
      climbing) - remote diagnosis without it is guesswork.
- [x] Vulkan slab overshoot: a new device-memory slab claimed a fixed
      4x chunk even when the plan needed less - up to three chunks
      over budget on large chunk sizes, which the headroom could not
      cover and the driver evicted the chunks around. Slabs now size to
      the chunks still needed.
- [x] Host RAM guard: every worker holds one chunk-sized readback buffer
      plus the run a chunk-sized reference; with huge chunks many
      workers could commit more RAM than the machine has. The GUI caps
      the worker count to what fits in physical memory, with a warning.
- [x] Uneven chunks: implemented as the partial last chunk in round 7
      (below). User confirmed the design before building.

## Round 7: partial last chunks on every backend

- [x] Partial last chunk: when the fill budget does not divide evenly
      into the selected chunk size, the remainder (at most one chunk
      size) becomes a smaller uneven final chunk instead of staying
      unused. All four backends (OpenCL, CUDA, ROCm, Vulkan) plan and
      allocate it; fill dispatch, readback, CRC (verified against the
      CRC of the matching prefix of the fill pattern), artifact scan,
      speed, per-chunk log lines, observer results and fail clustering
      all use the per-chunk size. "It needs to be correct on all chunk
      sizes": the math is 64 bit everywhere and the plan is exact.
- [x] Shared plan formula: vramPlanChunks() in VramPolicy.hpp is now
      the single source for the chunk plan; every backend and the GUI
      chunk map plan with it, so the map shows exactly what the run
      allocates. A budget below one chunk plans nothing and fails with
      a clear "chunk does not fit" line (Vulkan had no such guard).
- [x] GUI chunk map: the uneven last block draws at its share of the
      cell width; the hit test follows the drawn width, so clicks
      beside the sliver land in the gap, not in the block.
- [x] vram_plan_test: pins the plan math (int4 alignment, 1 MB
      threshold, too-small-budget refusal, the Win64 4096 MB chunk
      case that overflowed in round 3); ctest 4/4.
- [ ] Round-6 tail root cause: still needs the user's log from a slow
      3+-core run (chunk lines + SLOW CHUNK lines) to pin the 8/9 GB/s
      tail as over-allocation, paging or throttle.

## Round 8: OpenCL budgets over the free dedicated VRAM (DXGI)

User report: 7900 XTX, OpenCL, 128 MB chunks, 4 cores - chunks slow
down from ~156 on with VRAM at 99%. The math confirms over-allocation:
24 GB card, fixed headroom total/8 = 3 GB, plan = 168 chunks = 21 GB;
at chunk 156 the run holds 19.5 GB and 99% total means the desktop side
holds ~4.3 GB - more than the headroom - so the plan outruns the free
VRAM and WDDM evicts/paging starts. "It should be checking free vram,
not system ram - dedicated vram."

- [x] Free dedicated VRAM on Windows via DXGI: the adapter's LOCAL
      segment (dedicated VRAM; NON_LOCAL is the shared system memory)
      reports the budget the OS grants the process - staying under it is
      what keeps WDDM from paging. New DxgiVram.hpp/.cpp matches the
      adapter to the device by its dedicated memory size (25% tolerance,
      closest wins) and sanity-gates the figure (0 < budget <= dedicated;
      a software rasterizer's uncapped budget reads as 0).
- [x] OpenCL engine: the run fills the smaller of the headroom estimate
      and the DXGI budget; the VRAM line logs the budget when DXGI
      answers. plannedChunkCount() plans the same, and the chunk lines
      plus the SLOW CHUNK diagnostic now carry [free vram:...] like
      CUDA/ROCm do - a budget that shrinks mid-run is the smoking gun
      for another process grabbing VRAM.
- [x] GUI chunk map: the OpenCL plan caps at the same DXGI budget, so
      the desktop's share shows up as a shorter map instead of chunks
      the driver later evicts.
- [x] Fallback everywhere: no DXGI, no matching adapter, or an unsane
      figure keeps the previous headroom-based budget.
- [x] Verified: Linux ctest 4/4; mingw GUI+CLI build clean (only new
      import: dxgi.dll, a core Windows DLL); Wine smoke clean; the DXGI
      module exercised under Wine (match, re-query, re-match, sanity
      gate, close). Real-GPU behaviour pending the user's next run.
