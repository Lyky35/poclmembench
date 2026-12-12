# TODO - WinGUI 2.x (branch 2.0-WinGUI)

Working list, top to bottom. Commit + push after each completed step.

## 1. Compact UI redesign

- [ ] Platform row
  - [ ] CUDA version selector - shown when the CUDA backend is selected
  - [ ] ROCm selector - shown when the ROCm backend is selected
  - [ ] row stays as it was for OpenCL / Vulkan
- [ ] Device dropdown (unchanged position)
- [ ] Test backend radios: OpenCL / CUDA / ROCm / Vulkan
- [ ] Replace "Lazy chunking" with "Simultaneous chunks"
  - [ ] selectable control; enables a dropdown to pick X chunks from the
        available CPU cores
  - [ ] warning when X > 4: "may cause stability issues, or even crash
        your system"
- [ ] Chunk size dropdown: steps of *2 upwards, up to half of the GPU's VRAM
      (list rebuilt when the device changes)
- [ ] Two run buttons: "Run Test" and "Stress Test"

## 2. Chunk grid ("sectors") underneath the controls

- [ ] scales with the window size (cells resize, redraw on WM_SIZE)

## 3. Log underneath the grid

- [ ] on success: bold green "Test has completed successfully without issues"
- [ ] on failure (any chunk failed): bold red "Test has completed with ERRORS"
- [ ] when the log window is hidden: pop it up when the test finishes, and
      show the finished/failed result in the bottom status bar
- [ ] "Log to file" checkbox, UNCHECKED by default - no log files are created
      while it is unchecked

## 4. Stress Test - memory stresser (~80% GPU utilization, like memtest_vulkan)

- [ ] OpenCL backend
- [ ] CUDA backend
- [ ] ROCm backend
- [ ] Vulkan backend
- [ ] wired to the "Stress Test" button, runs until Stop, same grid/log

## 5. Memory address space / VRAM stick diagnostics (investigate + implement
     what the hardware/driver exposes)

- [ ] per-chunk address space information in the log (device address range
      of each chunk, per backend where available)
- [ ] cluster failing chunks by address range - hint at which VRAM region /
      stick is failing (or passing)
- [ ] investigate per-VRAM-module information (hwinfo-style per-module temps
      on GDDR6/7 cards, NVML memory temps, ROCm agent info, Vulkan) and
      include it where a backend provides it