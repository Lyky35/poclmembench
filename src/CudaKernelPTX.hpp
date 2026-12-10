// ---------------------------------------------------------------------------
// poclmembench WinGUI - CUDA fill kernel as PTX
//
// Two variants of the same tiny kernel are embedded:
//   CUDA_FILL_KERNEL_PTX_COMPAT  .target sm_50, PTX ISA 6.4
//   CUDA_FILL_KERNEL_PTX         .target sm_75, PTX ISA 6.4
// run() tries the compat variant first: PTX is forward compatible, so a
// sm_50 module JIT-loads on every NVIDIA GPU from Maxwell onwards, with
// drivers from the CUDA 9.2 era and newer. The sm_75 variant is the
// fallback for drivers that reject the older target.
//
// The kernel writes make_int4(125,125,125,125) - every 32 bit word of the
// buffer equals 125 (bytes 7D 00 00 00) - the same content the OpenCL and
// Vulkan kernels produce, so the host reference CRC matches.
//
// The body was validated with ptxas 13.5 (-arch=sm_75); it uses no
// instruction newer than PTX ISA 6.4. Do not edit by hand - regenerate and
// re-validate instead.
// ---------------------------------------------------------------------------
#ifndef CUDAKERNELPTX_H_
#define CUDAKERNELPTX_H_

#define CUDA_FILL_KERNEL_PTX_BODY \
	"\n" \
	"\t.visible .entry membench_fill(\n" \
	"\t.param .u64 membench_fill_param_0,\n" \
	"\t.param .u32 membench_fill_param_1\n" \
	")\n" \
	"{\n" \
	"\t.reg .pred \t%p<2>;\n" \
	"\t.reg .b32 \t%r<6>;\n" \
	"\t.reg .b64 \t%rd<5>;\n" \
	"\n" \
	"\n" \
	"\tld.param.u64 \t%rd1, [membench_fill_param_0];\n" \
	"\tld.param.u32 \t%r1, [membench_fill_param_1];\n" \
	"\tmov.u32 \t%r2, %ctaid.x;\n" \
	"\tmov.u32 \t%r3, %ntid.x;\n" \
	"\tmov.u32 \t%r4, %tid.x;\n" \
	"\tmad.lo.s32 \t%r5, %r2, %r3, %r4;\n" \
	"\tsetp.ge.s32 \t%p1, %r5, %r1;\n" \
	"\t@%p1 bra \t$L__BB0_2;\n" \
	"\n" \
	"\tcvta.to.global.u64 \t%rd2, %rd1;\n" \
	"\tmul.wide.s32 \t%rd3, %r5, 16;\n" \
	"\tadd.s64 \t%rd4, %rd2, %rd3;\n" \
	"\tmov.u32 \t%r5, 125;\n" \
	"\tst.global.v4.u32 \t[%rd4], {%r5, %r5, %r5, %r5};\n" \
	"\n" \
	"$L__BB0_2:\n" \
	"\tret;\n" \
	"\n" \
	"}\n"

static const char CUDA_FILL_KERNEL_PTX_COMPAT[] =
		".version 6.4\n.target sm_50\n.address_size 64\n"
		CUDA_FILL_KERNEL_PTX_BODY;

static const char CUDA_FILL_KERNEL_PTX[] =
		".version 6.4\n.target sm_75\n.address_size 64\n"
		CUDA_FILL_KERNEL_PTX_BODY;

#endif // CUDAKERNELPTX_H_
