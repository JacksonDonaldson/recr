"""Assembly and compiler inputs for the CPU outlining audit."""

from __future__ import annotations

from dataclasses import dataclass, replace
import os
from pathlib import Path
import shutil
import struct
import subprocess

from elftools.elf.elffile import ELFFile

from isa import ISA_REGISTRY
from recompiler.arm_target import ARM_ISAS, application_mapping
from recompiler.target import executable_target
from test import powerpc_toolchain


@dataclass(frozen=True)
class Variant:
    isa: str
    abi: str = ""
    single_only: bool = False


TARGETS = {name: Variant(name) for name in ISA_REGISTRY}
for isa in ARM_ISAS:
    TARGETS[isa] = Variant(isa, "soft")
    if isa != "cortex_m3":
        for abi in ("softfp", "hard"):
            TARGETS[f"{isa}_{abi}"] = Variant(isa, abi)
            if isa == "cortex_m7":
                TARGETS[f"{isa}_sp_{abi}"] = Variant(isa, abi, single_only=True)
for isa, base in (("riscv32", "ilp32"), ("riscv64", "lp64")):
    TARGETS[isa] = Variant(isa, base + "d")
    for abi in (base, base + "f"):
        TARGETS[f"{isa}_{abi}"] = Variant(isa, abi)
for name in powerpc_toolchain.ELFV1_TARGETS:
    TARGETS[name] = Variant(name.removesuffix("_elfv1"), "elfv1")


@dataclass(frozen=True)
class Target:
    triple: str
    qemu: str
    header: str
    entry: str
    setup: str
    save: str
    restore: str
    register: tuple[str, str] | None
    large: tuple[str, str]
    stack: str
    direct: str
    indirect: str
    recursive: str
    branch: str
    loop: tuple[str, str]
    live: tuple[str, str]
    add: str
    xor: str
    ret: str
    context: str
    cpu: str = ""
    abi: str = ""


def target_for(name: str) -> Target:
    variant = TARGETS[name]
    target = _template(variant.isa)
    if variant.abi == "elfv1":
        return replace(
            target, abi=variant.abi, header=".abiversion 1",
            entry="stdu 1,-128(1); bl drive; nop; mr 4,3; li 5,{size}; li 3,1; li 0,4; sc; li 3,0; li 0,1; sc",
            save="mflr 0; stdu 1,-128(1); std 0,144(1)",
            restore="ld 0,144(1); addi 1,1,128; mtlr 0",
            direct="bl .Lnoop",
            indirect="std 2,40(1); ld 12,0(4); ld 2,8(4); ld 11,16(4); mtctr 12; bctrl; ld 2,40(1)",
            recursive="cmpwi 3,0; beq 1f; li 3,0; bl .L{site}; 1:",
        )
    cpu = target.cpu
    if variant.isa in ARM_ISAS:
        if variant.abi == "soft" and cpu == "cortex_a9":
            cpu += "-neon-vfp3-vfp3d16-vfp3sp-vfp3d16sp-vfp2-vfp2sp"
        if variant.abi != "soft" and cpu != "cortex_a9":
            cpu += {"cortex_m4": "+vfp4d16sp", "cortex_m7": "+fp_armv8d16",
                    "cortex_m33": "+fp_armv8d16sp"}[cpu]
            if variant.single_only:
                cpu += "sp"
    return replace(target, abi=variant.abi, cpu=cpu)


def _template(name: str) -> Target:
    if name in ("x86", "x86_64"):
        wide = name == "x86_64"
        sp = "rsp" if wide else "esp"
        frame = 40 if wide else 28
        slot = f"[{sp}-{8 if wide else 4}]"
        return Target(
            triple="x86_64" if wide else "x86",
            qemu="x86_64" if wide else "i386",
            header=".intel_syntax noprefix",
            entry=(
                "call drive; mov rsi,rax; mov edx,{size}; mov edi,1; mov eax,1; syscall; xor edi,edi; mov eax,60; syscall"
                if wide else
                "call drive; mov ecx,eax; mov edx,{size}; mov ebx,1; mov eax,4; int 0x80; xor ebx,ebx; mov eax,1; int 0x80"
            ),
            setup="mov eax,edi" if wide else "mov eax,[esp+4]; mov edx,[esp+8]",
            save=f"sub {sp},{frame}",
            restore=f"add {sp},{frame}",
            register=None,
            large=(f"sub {sp},1024", f"add {sp},1024"),
            stack=f"mov [{sp}+8],eax; mov eax,[{sp}+8]",
            direct="call noop",
            indirect="call rsi" if wide else "call edx",
            recursive=(
                "test edi,edi; jz 1f; xor edi,edi; call {site}; 1:" if wide else
                "test eax,eax; jz 1f; sub esp,8; push edx; push 0; call {site}; add esp,16; 1:"
            ),
            branch="test eax,eax; jz 1f",
            loop=("mov ecx,3", "dec ecx; jnz 1b"),
            live=(f"mov dword ptr {slot},47", f"add eax,{slot}"),
            add="add eax,{}",
            xor="xor eax,{}",
            ret="ret",
            context="lea rcx,[rip+noop]" if wide else "call 1f; 1:; pop ecx",
        )
    if name.startswith("riscv"):
        store, load = ("sd", "ld") if name == "riscv64" else ("sw", "lw")
        return Target(
            triple=name,
            qemu=name,
            header=".option norvc\n.option norelax",
            entry="call drive; mv a1,a0; li a2,{size}; li a0,1; li a7,64; ecall; li a0,0; li a7,93; ecall",
            setup="",
            save=f"addi sp,sp,-32; {store} ra,24(sp)",
            restore=f"{load} ra,24(sp); addi sp,sp,32",
            register=("mv t2,ra", "mv ra,t2"),
            large=("addi sp,sp,-1024", "addi sp,sp,1024"),
            stack="sw a0,8(sp); lw a0,8(sp)",
            direct="jal ra,noop",
            indirect="jalr ra,a1,0",
            recursive="beqz a0,1f; li a0,0; jal ra,{site}; 1:",
            branch="beqz a0,1f",
            loop=("li t1,3", "addi t1,t1,-1; bnez t1,1b"),
            live=("mv t0,a0", "add a0,a0,t0"),
            add="addi a0,a0,{}",
            xor="xori a0,a0,{}",
            ret="ret",
            context="auipc t2,0",
        )
    if name == "aarch64":
        return Target(
            triple=name,
            qemu=name,
            header="",
            entry="bl drive; mov x1,x0; mov x2,{size}; mov x0,1; mov x8,64; svc 0; mov x0,0; mov x8,93; svc 0",
            setup="",
            save="stp x29,x30,[sp,#-32]!",
            restore="ldp x29,x30,[sp],#32",
            register=("mov x9,x30", "mov x30,x9"),
            large=("sub sp,sp,#1024", "add sp,sp,#1024"),
            stack="str w0,[sp,#16]; ldr w0,[sp,#16]",
            direct="bl noop",
            indirect="blr x1",
            recursive="cbz w0,1f; mov w0,0; bl {site}; 1:",
            branch="cbz w0,1f",
            loop=("mov w2,3", "subs w2,w2,#1; b.ne 1b"),
            live=("", "eor w0,w0,w30"),
            add="add w0,w0,#{}",
            xor="eor w0,w0,#{}",
            ret="ret",
            context="adr x10,noop",
        )
    if name == "armv7a":
        return Target(
            triple="arm", cpu="cortex_a9", qemu="arm", header=".syntax unified\n.arm",
            entry="bl drive; mov r1,r0; movw r2,#{size}; mov r0,#1; mov r7,#4; svc 0; mov r0,#0; mov r7,#1; svc 0",
            setup="", save="push {r4,lr}; sub sp,#24", restore="add sp,#24; pop {r4,lr}",
            register=("mov r3,lr", "mov lr,r3"), large=("sub sp,sp,#1024", "add sp,sp,#1024"),
            stack="str r0,[sp,#8]; ldr r0,[sp,#8]", direct="bl noop", indirect="blx r1",
            recursive="cmp r0,#0; beq 1f; mov r0,#0; bl {site}; 1:", branch="cmp r0,#0; beq 1f",
            loop=("mov r2,#3", "subs r2,#1; bne 1b"), live=("", "eor r0,r0,lr"),
            add="add r0,r0,#{}", xor="eor r0,r0,#{}", ret="bx lr", context="add r3,pc,#8192",
        )
    if name.startswith("cortex_m") or name == "armv7a_thumb":
        return Target(
            triple="thumb", cpu="cortex_a9" if name == "armv7a_thumb" else name,
            qemu="arm",
            header=".syntax unified\n.thumb",
            entry="bl drive; mov r1,r0; movw r2,#{size}; movs r0,#1; movs r7,#4; svc 0; movs r0,#0; movs r7,#1; svc 0",
            setup="",
            save="push {r4,lr}; sub sp,#24",
            restore="add sp,#24; pop.w {r4,lr}",
            register=("mov r3,lr", "mov lr,r3"),
            large=("sub.w sp,sp,#1024", "add.w sp,sp,#1024"),
            stack="str r0,[sp,#8]; ldr r0,[sp,#8]",
            direct="bl noop",
            indirect="blx r1",
            recursive="cmp r0,#0; beq 1f; movs r0,#0; bl {site}; 1:",
            branch="cmp r0,#0; beq 1f",
            loop=("movs r2,#3", "subs r2,#1; bne 1b"),
            live=("", "eor.w r0,r0,lr"),
            add="add.w r0,r0,#{}",
            xor="eor.w r0,r0,#{}",
            ret="bx lr",
            context="adr.w r3,noop",
        )
    if name.startswith("mips"):
        from test.mips_toolchain import TARGETS

        wide = name.startswith("mips64")
        add, store, load = ("daddiu", "sd", "ld") if wide else ("addiu", "sw", "lw")
        write, exit_nr = (5001, 5058) if wide else (4004, 4001)
        return Target(
            triple=TARGETS[name], qemu=TARGETS[name], header=".set noreorder\n.option pic0",
            entry=(f"{add} $sp,$sp,-32; jal drive; nop; move $5,$2; li $6,{{size}}; li $4,1; "
                   f"li $2,{write}; syscall; li $4,0; li $2,{exit_nr}; syscall"),
            setup="move $2,$4",
            save=f"{add} $sp,$sp,-48; {store} $ra,40($sp)",
            restore=f"{load} $ra,40($sp); {add} $sp,$sp,48",
            register=("move $8,$ra", "move $ra,$8"),
            large=(f"{add} $sp,$sp,-1024", f"{add} $sp,$sp,1024"),
            stack="sw $2,24($sp); lw $2,24($sp)",
            direct="jal noop; nop", indirect="jalr $5; nop",
            recursive="beqz $4,1f; nop; move $4,$0; jal {site}; nop; 1:",
            branch="beqz $2,1f; nop", loop=("li $6,3", "addiu $6,$6,-1; bnez $6,1b; nop"),
            live=("", "xor $2,$2,$ra"), add="addiu $2,$2,{}", xor="xori $2,$2,{}",
            ret="jr $ra; nop", context="sync",
        )
    wide = name != "ppc32"
    return Target(
        triple={"ppc32": "powerpc", "ppc64": "powerpc64", "ppc64le": "powerpc64le"}[name],
        qemu=name if wide else "ppc",
        header=".abiversion 2" if wide else "",
        entry=(
            "addi 1,1,-128; lis 12,drive@ha; addi 12,12,drive@l; mtctr 12; bctrl; mr 4,3; li 5,{size}; "
            "li 3,1; li 0,4; sc; li 3,0; li 0,1; sc"
        ),
        setup="",
        save="mflr 0; stdu 1,-32(1); std 0,48(1)" if wide else "mflr 0; stwu 1,-32(1); stw 0,36(1)",
        restore=("ld 0,48(1)" if wide else "lwz 0,36(1)") + "; addi 1,1,32; mtlr 0",
        register=("mflr 12", "mtlr 12"),
        large=("addi 1,1,-1024", "addi 1,1,1024"),
        stack="stw 3,24(1); lwz 3,24(1)",
        direct="bl noop",
        indirect="mtctr 4; bctrl",
        recursive="cmpwi 3,0; beq 1f; li 3,0; bl {site}; 1:",
        branch="cmpwi 3,0; beq 1f",
        loop=("li 5,3", "addic. 5,5,-1; bne 1b"),
        live=("", "mflr 6; xor 3,3,6"),
        add="addi 3,3,{}",
        xor="xori 3,3,{}",
        ret="blr",
        context="sync",
    )


def families(t: Target) -> dict[str, tuple[str, str]]:
    """Wrap the same eight instructions with different frame and control flow."""
    cases = {
        "bare": ("", ""),
        "small": (t.save, t.restore),
        "large": (t.save + "; " + t.large[0], t.large[1] + "; " + t.restore),
        "direct": (t.save + "; " + t.direct, t.restore),
        "indirect": (t.save + "; " + t.indirect, t.restore),
        "recursive": (t.save + "; " + t.recursive, t.restore),
        "before": (t.save, t.direct + "; " + t.restore),
        "between": (t.save + "; " + t.direct, t.direct + "; " + t.restore),
        "branch": (t.save + "; " + t.branch, "1:; " + t.restore),
        "returns": (t.save, t.branch + "; " + t.restore + "; " + t.ret + "; 1:; " + t.restore),
        "loop": (t.save + "; " + t.loop[0] + "; 1:", t.loop[1] + "; " + t.restore),
        "stack": (t.save, t.restore),
        "context": (t.save + "; " + t.context, t.restore),
    }
    if t.register:
        cases["register"] = t.register
    if t.triple in ("x86", "x86_64", "riscv32", "riscv64"):
        cases["varied"] = cases["direct"]
    for family, (prefix, suffix) in list(cases.items()):
        if t.triple.startswith("riscv"):
            # A saved ra can be borrowed even when an unlifted caller observes
            # t0. Reading ra before the restore removes that last option.
            if family != "bare":
                cases["restore_" + family] = (prefix, suffix)
            cases["live_return_" + family] = (prefix, "add a0,a0,ra; " + suffix)
            suffix = suffix.replace("ret", "li t0,7; ret") + "; li t0,7"
            cases[family] = (prefix, suffix)
            suffix = "add a0,a0,ra; " + suffix
        if family != "bare" or t.register is None or t.triple.startswith("riscv"):
            cases["live_" + family] = (prefix + "; " + t.live[0], t.live[1] + "; " + suffix)
    return cases


def _variant(t: Target, index: int, prefix: str, suffix: str) -> tuple[str, str, str]:
    # Remove the shared setup before the call without changing the arithmetic.
    if t.triple == "x86_64":
        setup = ("mov eax,edi", "lea eax,[rdi]", "imul eax,edi,1")[index]
    elif t.triple == "x86":
        setup = ("mov eax,[esp+4]", "imul eax,[esp+4],1", "mov ecx,[esp+4]; mov eax,ecx")[index]
    else:
        setup = t.setup
        prefix, suffix = (s.replace("32", str(32 + 16 * index)).replace("24", str(24 + 16 * index))
                          for s in (prefix, suffix))
    return setup, prefix, suffix


def assembly(t: Target, size: int) -> str:
    def function(name: str, *body: str) -> str:
        lines = [f".global {name}", f".type {name},%function"]
        if t.abi == "elfv1":
            lines.extend(('.pushsection ".opd","aw"', ".balign 8", name + ":",
                          f".quad .L{name},.TOC.@tocbase,0", ".popsection"))
            lines.extend((f".L{name}:", *body, f".size {name},.-.L{name}"))
            return "\n".join(lines).replace("; ", "\n")
        if t.triple == "thumb":
            lines.append(".thumb_func")
        lines.extend((name + ":", *body, f".size {name},.-{name}"))
        return "\n".join(lines).replace("; ", "\n")

    source = [".text", t.header, function("_start", t.entry.format(size=size)), function("noop", t.ret)]
    for family, (before, after) in families(t).items():
        base = family.removeprefix("live_return_").removeprefix("live_").removeprefix("restore_")
        body = [op.format(k) for op, k in zip([t.add, t.xor] * 4, [5, 1, 17, 3, 19, 7, 29, 15])]
        if base == "stack":
            body.insert(4, t.stack)
        for i in range(3):
            site = f"{family}_{i}"
            setup, prefix, suffix = t.setup, before, after
            if base == "varied":
                setup, prefix, suffix = _variant(t, i, before, after)
            source.append(function(site, setup, prefix.replace("{site}", site),
                                   site + "_begin:", *body, site + "_end:", suffix, t.ret))
            if family.startswith(("live_return_", "restore_")):
                # The wrapper is executed but deliberately omitted from the lifted functions.
                source.append(function("observe_" + site, t.save, "li t0,37", "call " + site,
                                       "add a0,a0,t0", t.restore, t.ret))
    source.append(f".balign 16\nspare:\n.space {SPACE * (len(families(t)) + len(LEVELS))}")
    return "\n".join(source) + "\n"


SPACE = 256
LEVELS = {"O2": ["-O2"], "Os": ["-Os"], "pic": ["-Os", "-fPIC"]}


def _check_float_results(output: bytes) -> None:
    """Check the last nine words of each ARM and RISC-V row independently."""
    stride = len(output) // 3
    for k, value in enumerate((0, 11, 0xffffffcc)):
        # IEEE single 1.5 and the high word of IEEE double -2.5.
        x = (value ^ 0x3fc00000 ^ 0xc0040000) + 9
        x = ((x ^ (x >> 7)) * 197) & 0xffffffff
        x = ((x ^ (x << 9)) * 113) & 0xffffffff
        x ^= x >> 5
        expected = tuple(x + i for i in (1, 2, 3)) * len(LEVELS)
        actual = struct.unpack_from("<9I", output, (k + 1) * stride - 36)
        if actual != expected:
            raise ValueError(f"floating-point arguments failed on input {value}: {actual} != {expected}")


def _write_sources(directory: Path, t: Target) -> int:
    names = [f"{family}_{i}" for family in (*families(t), *LEVELS) for i in range(3)]
    names = ["observe_" + name if name.startswith(("live_return_", "restore_")) else name for name in names]
    declarations, calls = [], []
    params, arguments, setup = "unsigned x, callback fn", "inputs[k], noop", ""
    if t.cpu or t.triple.startswith("riscv"):
        # Bit casts exercise both parameter widths without soft-float helper libraries.
        params, arguments = "unsigned x, float a, double b", "inputs[k], 1.5f, -2.5"
        setup = ("x ^= ((union { float f; unsigned u; }){a}).u;"
                 "x ^= ((union { double d; unsigned u[2]; }){b}).u[1];")
    for i, name in enumerate(names):
        compiled = name.rpartition("_")[0] in LEVELS
        declarations.append(f"unsigned {name}({params if compiled else 'unsigned, callback'});")
        args = arguments if compiled else "inputs[k], noop"
        calls.append(f"out[{len(names)} * k + {i}] = {name}({args});")
    size = 4 * len(calls) * 3
    (directory / "cases.s").write_text(assembly(t, size))
    (directory / "driver.c").write_text("\n".join([
        "typedef void (*callback)(void);", "void noop(void);", *declarations,
        "unsigned bump(unsigned x) { return x + 9; }",
        f"unsigned *drive(void) {{ static unsigned out[{len(calls) * 3}];",
        # The eight operations map 0xffffffcc to zero, exercising both returns.
        "unsigned inputs[] = {0, 11, 0xffffffcc};",
        "for (unsigned k = 0; k < 3; ++k) {", *calls, "} return out; }",
    ]))
    for level in LEVELS:
        (directory / f"{level}.c").write_text("typedef void (*callback)(void);\nunsigned bump(unsigned);\n" + "\n".join(
            f"unsigned {level}_{i}({params}) {{ {setup} x = bump(x);"
            " x ^= x >> 7; x *= 197; x ^= x << 9; x *= 113; x ^= x >> 5;"
            f" return x + {i + 1}; }}" for i in range(3)
        ))
    return size


def _build_elfv1(directory: Path, cc: list[str], *, little: bool) -> None:
    # Zig emits ELFv1 descriptors but its object writer sets the ELFv2
    # flag. Assemble the compiler output and link with GNU binutils.
    for unit, flags in {**LEVELS, "driver": ["-Os"]}.items():
        subprocess.run([*cc, *flags, "-g0", "-fno-addrsig", "-S", unit + ".c", "-o", unit + ".s"],
                       cwd=directory, check=True)
    units = ("cases", "driver", *LEVELS)
    for unit in units:
        subprocess.run(["powerpc64-linux-gnu-as", "-a64", "-le" if little else "-be", unit + ".s", "-o", unit + ".o"],
                       cwd=directory, check=True)
    subprocess.run(["powerpc64-linux-gnu-ld", "-melf64lppc" if little else "-melf64ppc", *(unit + ".o" for unit in units),
                    "-o", "original"], cwd=directory, check=True)


def build(directory: Path, t: Target) -> tuple[Path, int]:
    size = _write_sources(directory, t)
    target = [t.triple + "-linux-musl"]
    if t.cpu:
        target = [t.triple + "-linux-musleabi" + ("hf" if t.abi == "hard" else ""), "-mcpu=" + t.cpu]
    elif t.triple.startswith("riscv") or t.abi == "elfv1":
        target.append("-mabi=" + t.abi)
    cc = [os.environ.get("ZIG", "zig"), "cc", "-target", *target, "-g", "-fno-pic",
          "-fno-stack-protector", "-fno-unwind-tables", "-fno-asynchronous-unwind-tables"]
    if t.abi == "elfv1":
        _build_elfv1(directory, cc, little=t.triple == "powerpc64le")
        return directory / "original", size
    for level, flags in LEVELS.items():
        subprocess.run([*cc, *flags, "-c", level + ".c", "-o", level + ".o"], cwd=directory, check=True)
    link = ["-Wl,-e,_start"] if t.triple.startswith("mips") else []
    if t.triple == "arm":
        # Unaligned bytes across an A32 call resemble an interior pointer
        # to branch_1 at the default link address.
        link.append("-Wl,--image-base=0x08000000")
    subprocess.run([
        *cc, "-Os", "-static", "-nostdlib", *link, "driver.c", "cases.s",
        *(level + ".o" for level in LEVELS), "-o", "original",
    ], cwd=directory, check=True)
    return directory / "original", size


def verify_abi(original: Path, name: str) -> None:
    variant = TARGETS[name]
    with original.open("rb") as stream:
        elf = ELFFile(stream)
        if variant.isa in powerpc_toolchain.TARGETS:
            powerpc_toolchain.verify_abi(elf, name)
        elif variant.isa in ARM_ISAS:
            target = executable_target(elf)
            isa = "cortex_m4" if variant == Variant("cortex_m7", "soft") else variant.isa
            if (target.isa != isa or target.arm.float_abi != variant.abi
                    or target.arm.single_only != variant.single_only
                    or variant.isa.startswith("armv7a") and application_mapping(elf).mixed):
                raise ValueError(f"{name}: unexpected {target.isa} profile or ABI {target.arm}")
        elif variant.isa.startswith("riscv"):
            target = executable_target(elf)
            if target.isa != variant.isa or f"-mabi={variant.abi}" not in target.compiler_flags:
                raise ValueError(f"{name}: unexpected {target.isa} ABI flags {target.flags:#x}")


def run_original(directory: Path, name: str, target: Target) -> tuple[Path, str, bytes]:
    """Build and execute the unmodified audit workload for one target."""
    qemu = f"qemu-{target.qemu}"
    runner = (os.environ.get(name.upper() + "_QEMU") or os.environ.get(TARGETS[name].isa.upper() + "_QEMU")
              or shutil.which(qemu + "-static") or shutil.which(qemu))
    if not runner:
        raise RuntimeError(f"Missing {qemu}")
    original, size = build(directory, target)
    verify_abi(original, name)
    output = subprocess.check_output([runner, original], timeout=15)
    if len(output) != size:
        raise RuntimeError(f"{name}: {runner} returned {len(output)} bytes, expected {size}")
    if target.cpu or target.triple.startswith("riscv"):
        _check_float_results(output)
    return original, runner, output
