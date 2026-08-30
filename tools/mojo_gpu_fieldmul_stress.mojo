"""Stress the 32-bit-limb modular multiply on the GPU against the CPU.

    ./tools/mojo.sh run tools/mojo_gpu_fieldmul_stress.mojo
    ./tools/mojo.sh run -O0 tools/mojo_gpu_fieldmul_stress.mojo

Companion to `mojo_gpu_fieldmul_bug_repro.mojo`, which is the minimal filed
case: four threads, one fixed product. This is the wide version -- 65,536
random operand pairs, one product per thread, every result checked against the
identical `FeGpu` code run on the host. A miscompile that only appears for some
operand patterns, or only under the register pressure of a full launch, is
caught here and not there.

It also counts all-zero results, which is the specific signature of the PTX
miscompile: the reduction runs as if its accumulator were zero.

Used to establish that the NVIDIA/PTX field-multiply bug does not affect the
Metal backend. Run it first when bringing this project up on a new GPU or a new
toolchain -- it is a few seconds and it distinguishes "our kernel is wrong" from
"the backend is wrong".
"""

from max.gpu.host import DeviceContext
from std.gpu import global_idx

from secp256k1.gpu32 import FeGpu

comptime Words = Pointer[UInt32, MutAnyOrigin]


def kmul(a: Words, b: Words, dst: Words, n: Int64):
    var i = global_idx.x
    if Int64(i) >= n:
        return
    var base = Int(i) * 8
    var x = Array[UInt32, 8](fill=0)
    var y = Array[UInt32, 8](fill=0)
    for j in range(8):
        x[j] = a[unsafe_offset = base + j]
        y[j] = b[unsafe_offset = base + j]
    var p = FeGpu(x^) * FeGpu(y^)
    for j in range(8):
        dst[unsafe_offset = base + j] = p.n[j]


def main() raises:
    var dev = DeviceContext()
    print("device:", dev.name())

    var n = 1 << 16
    var seed: UInt32 = 987654321
    var aw = List[UInt32](capacity=n * 8)
    var bw = List[UInt32](capacity=n * 8)
    for _ in range(n * 8):
        seed = seed * 1664525 + 1013904223
        aw.append(seed)
        seed = seed * 1664525 + 1013904223
        bw.append(seed)

    var ha = dev.enqueue_create_host_buffer[DType.uint32](n * 8)
    var hb = dev.enqueue_create_host_buffer[DType.uint32](n * 8)
    dev.synchronize()
    for i in range(n * 8):
        ha[i] = aw[i]
        hb[i] = bw[i]
    var da = dev.enqueue_create_buffer[DType.uint32](n * 8)
    var db = dev.enqueue_create_buffer[DType.uint32](n * 8)
    var dd = dev.enqueue_create_buffer[DType.uint32](n * 8)
    dev.enqueue_copy(dst_buf=da, src_buf=ha)
    dev.enqueue_copy(dst_buf=db, src_buf=hb)
    dev.enqueue_function[kmul](
        da.unsafe_ptr(), db.unsafe_ptr(), dd.unsafe_ptr(), Int64(n),
        grid_dim=(n + 31) // 32, block_dim=32,
    )
    var hd = dev.enqueue_create_host_buffer[DType.uint32](n * 8)
    dev.enqueue_copy(dst_buf=hd, src_buf=dd)
    dev.synchronize()

    var bad = 0
    var zero_results = 0
    for i in range(n):
        var x = Array[UInt32, 8](fill=0)
        var y = Array[UInt32, 8](fill=0)
        for j in range(8):
            x[j] = aw[i * 8 + j]
            y[j] = bw[i * 8 + j]
        var want = FeGpu(x^) * FeGpu(y^)
        var acc: UInt32 = 0
        for j in range(8):
            acc |= hd[i * 8 + j]
            if hd[i * 8 + j] != want.n[j]:
                bad += 1
                break
        if acc == 0:
            zero_results += 1

    print("products checked :", n)
    print("all-zero results :", zero_results, "(the PTX failure mode)")
    print("mismatches       :", bad)
    if bad != 0:
        print("MISCOMPILED")
    else:
        print("OK -- every product matches the CPU")
