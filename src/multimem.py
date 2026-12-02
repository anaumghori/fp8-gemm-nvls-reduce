from typing import Optional, Tuple
from cutlass._mlir import ir
from cutlass._mlir.dialects import llvm
from cutlass.cute.typing import Float32, Int32, Int64, Pointer
from cutlass.cutlass_dsl import T, dsl_user_op


@dsl_user_op
def multimem_ld_reduce_add_f32x4(
    mc_ptr: Pointer,
    *,
    loc: Optional[ir.Location] = None,
    ip: Optional[ir.InsertionPoint] = None,
) -> Tuple[Float32, Float32, Float32, Float32]:
    ptr_int = mc_ptr.toint(loc=loc, ip=ip).ir_value(loc=loc, ip=ip)
    regs = llvm.inline_asm(
        ir.Type.parse("!llvm.struct<(f32,f32,f32,f32)>"),
        [ptr_int],
        "multimem.ld_reduce.weak.global.add.v4.f32 {$0, $1, $2, $3}, [$4];",
        "=f,=f,=f,=f,l,~{memory}",
        has_side_effects=True,
        asm_dialect=0,
        loc=loc,
        ip=ip,
    )
    return tuple(
        Float32(llvm.extractvalue(T.f32(), regs, [i], loc=loc, ip=ip))
        for i in range(4)
    )


@dsl_user_op
def multimem_ld_reduce_add_bf16x2x4(
    mc_ptr: Pointer,
    *,
    loc: Optional[ir.Location] = None,
    ip: Optional[ir.InsertionPoint] = None,
) -> Tuple[Int32, Int32, Int32, Int32]:
    ptr_int = mc_ptr.toint(loc=loc, ip=ip).ir_value(loc=loc, ip=ip)
    regs = llvm.inline_asm(
        ir.Type.parse("!llvm.struct<(i32,i32,i32,i32)>"),
        [ptr_int],
        "multimem.ld_reduce.weak.global.add.acc::f32.v4.bf16x2 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l,~{memory}",
        has_side_effects=True,
        asm_dialect=0,
        loc=loc,
        ip=ip,
    )
    return tuple(
        Int32(llvm.extractvalue(T.i32(), regs, [i], loc=loc, ip=ip))
        for i in range(4)
    )


@dsl_user_op
def multimem_st_b32x4(
    mc_ptr: Pointer,
    w0: Int32,
    w1: Int32,
    w2: Int32,
    w3: Int32,
    *,
    loc: Optional[ir.Location] = None,
    ip: Optional[ir.InsertionPoint] = None,
) -> None:
    llvm.inline_asm(
        None,
        [
            mc_ptr.toint(loc=loc, ip=ip).ir_value(loc=loc, ip=ip),
            w0.ir_value(loc=loc, ip=ip),
            w1.ir_value(loc=loc, ip=ip),
            w2.ir_value(loc=loc, ip=ip),
            w3.ir_value(loc=loc, ip=ip),
        ],
        "multimem.st.weak.global.v4.f32 [$0], {$1, $2, $3, $4};",
        "l,r,r,r,r,~{memory}",
        has_side_effects=True,
        asm_dialect=0,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def multimem_st_b32x2(
    mc_ptr: Pointer,
    w0: Int32,
    w1: Int32,
    *,
    loc: Optional[ir.Location] = None,
    ip: Optional[ir.InsertionPoint] = None,
) -> None:
    llvm.inline_asm(
        None,
        [
            mc_ptr.toint(loc=loc, ip=ip).ir_value(loc=loc, ip=ip),
            w0.ir_value(loc=loc, ip=ip),
            w1.ir_value(loc=loc, ip=ip),
        ],
        "multimem.st.weak.global.v2.f32 [$0], {$1, $2};",
        "l,r,r,~{memory}",
        has_side_effects=True,
        asm_dialect=0,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def multimem_red_add1_release_gpu(
    mc_ptr: Pointer,
    *,
    loc: Optional[ir.Location] = None,
    ip: Optional[ir.InsertionPoint] = None,
) -> None:
    llvm.inline_asm(
        None,
        [mc_ptr.toint(loc=loc, ip=ip).ir_value(loc=loc, ip=ip)],
        "multimem.red.release.gpu.global.add.s32 [$0], 1;",
        "l,~{memory}",
        has_side_effects=True,
        asm_dialect=0,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def multimem_red_add1_release_sys(
    mc_ptr: Pointer,
    *,
    loc: Optional[ir.Location] = None,
    ip: Optional[ir.InsertionPoint] = None,
) -> None:
    """Increment the counter at ``mc_ptr`` on every rank with system-scope release."""
    llvm.inline_asm(
        None,
        [mc_ptr.toint(loc=loc, ip=ip).ir_value(loc=loc, ip=ip)],
        "multimem.red.release.sys.global.add.s32 [$0], 1;",
        "l,~{memory}",
        has_side_effects=True,
        asm_dialect=0,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def st_global_b32x4(
    out_ptr: Pointer,
    w0: Int32,
    w1: Int32,
    w2: Int32,
    w3: Int32,
    *,
    loc: Optional[ir.Location] = None,
    ip: Optional[ir.InsertionPoint] = None,
) -> None:
    llvm.inline_asm(
        None,
        [
            out_ptr.toint(loc=loc, ip=ip).ir_value(loc=loc, ip=ip),
            w0.ir_value(loc=loc, ip=ip),
            w1.ir_value(loc=loc, ip=ip),
            w2.ir_value(loc=loc, ip=ip),
            w3.ir_value(loc=loc, ip=ip),
        ],
        "st.global.v4.b32 [$0], {$1, $2, $3, $4};",
        "l,r,r,r,r,~{memory}",
        has_side_effects=True,
        asm_dialect=0,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def st_global_b32x2(
    out_ptr: Pointer,
    w0: Int32,
    w1: Int32,
    *,
    loc: Optional[ir.Location] = None,
    ip: Optional[ir.InsertionPoint] = None,
) -> None:
    llvm.inline_asm(
        None,
        [
            out_ptr.toint(loc=loc, ip=ip).ir_value(loc=loc, ip=ip),
            w0.ir_value(loc=loc, ip=ip),
            w1.ir_value(loc=loc, ip=ip),
        ],
        "st.global.v2.b32 [$0], {$1, $2};",
        "l,r,r,~{memory}",
        has_side_effects=True,
        asm_dialect=0,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def read_timer_ns(*, loc: Optional[ir.Location] = None, ip: Optional[ir.InsertionPoint] = None) -> Int64:
    value = llvm.inline_asm(
        ir.Type.parse("!llvm.struct<(i64)>"),
        [],
        "mov.u64 $0, %globaltimer;",
        "=l",
        has_side_effects=True,
        asm_dialect=0,
        loc=loc,
        ip=ip,
    )
    return Int64(llvm.extractvalue(T.i64(), value, [0], loc=loc, ip=ip))


@dsl_user_op
def nanosleep(
    nanoseconds: int,
    *,
    loc: Optional[ir.Location] = None,
    ip: Optional[ir.InsertionPoint] = None,
) -> None:
    """Back off polling threads to avoid thrashing the flag cache line."""
    llvm.inline_asm(
        None,
        [],
        f"nanosleep.u32 {int(nanoseconds)};",
        "",
        has_side_effects=True,
        asm_dialect=0,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def trap_device(*, loc: Optional[ir.Location] = None, ip: Optional[ir.InsertionPoint] = None) -> None:
    """Abort the kernel cleanly on a bounded-wait timeout."""
    llvm.inline_asm(
        None,
        [],
        "trap;",
        "",
        has_side_effects=True,
        asm_dialect=0,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def pack_bf16x2(
    lo: Float32,
    hi: Float32,
    *,
    loc: Optional[ir.Location] = None,
    ip: Optional[ir.InsertionPoint] = None,
) -> Int32:
    packed = llvm.inline_asm(
        ir.Type.parse("!llvm.struct<(i32)>"),
        [lo.ir_value(loc=loc, ip=ip), hi.ir_value(loc=loc, ip=ip)],
        "cvt.rn.bf16x2.f32 $0, $2, $1;",
        "=r,f,f",
        has_side_effects=False,
        asm_dialect=0,
        loc=loc,
        ip=ip,
    )
    return Int32(llvm.extractvalue(T.i32(), packed, [0], loc=loc, ip=ip))
