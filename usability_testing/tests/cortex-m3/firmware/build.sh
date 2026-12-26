#!/bin/sh
# Build the same Zephyr shell sample for the selected emulated machine.
set -eu
arch=$1
app=/zephyr/samples/subsys/shell/shell_module
prefix=arm-none-eabi
base=0
set --
case "$arch" in
    cortex_m3)
        board=qemu_cortex_m3 ;;
    cortex_m4|cortex_m4f|cortex_m7)
        # AN386 and AN500 share AN385's UART, timer and memory layout.
        # Zephyr 3.7 ships only the M3 description of this family.
        board=mps2/an385
        case "$arch" in
            cortex_m7) cpu=7 ;;
            *) cpu=4 ;;
        esac
        sed -i "s/arm,cortex-m3/arm,cortex-m$cpu/" /zephyr/boards/arm/mps2/mps2_an385.dts
        sed -i "s/CPU_CORTEX_M3$/CPU_CORTEX_M$cpu/" /zephyr/soc/arm/mps2/Kconfig
        if [ "$arch" != cortex_m4 ]; then
            sed -i '/select CPU_CORTEX_M[47]$/a\	select CPU_HAS_FPU' /zephyr/soc/arm/mps2/Kconfig
            set -- -DCONFIG_FPU=y
        fi ;;
    cortex_m33)
        # AN505 uses the secure CPU0 memory map with DSP and FPU enabled.
        board=mps2/an521/cpu0
        base=0x10000000
        sed -i '/select CPU_CORTEX_M33$/a\	select CPU_HAS_FPU\n	select ARMV8_M_DSP' /zephyr/soc/arm/mps2/Kconfig
        set -- -DCONFIG_FPU=y ;;
    armv7a|armv7a_thumb|armv7a_mixed)
        board=qemu_cortex_a9
        base=0x100000
        case "$arch" in
            armv7a_thumb)
                # Cortex-A9 resets in ARM state. Compile the C code in Thumb.
                sed -i '/^config ARMV7_A$/,/^$/s/select ISA_ARM/select ISA_ARM\n	select ISA_THUMB2/' \
                    /zephyr/arch/arm/core/cortex_a_r/Kconfig
                set -- -DCONFIG_COMPILER_ISA_THUMB2=y ;;
            armv7a_mixed)
                # Keep remove and show in ARM state.
                sed -i 's/^static int cmd_dynamic_\(execute\|add\)(/static __attribute__((target("thumb"))) int cmd_dynamic_\1(/' \
                    "$app/src/dynamic_cmd.c" ;;
        esac
        linker=arm/cortex_a_r ;;
    aarch64)
        board=qemu_cortex_a53/qemu_cortex_a53/xip
        prefix=aarch64-linux-gnu
        export ZEPHYR_TOOLCHAIN_VARIANT=cross-compile CROSS_COMPILE=/usr/bin/$prefix-
        # The Linux runtime for out-of-line atomics requires getauxval.
        set -- -DEXTRA_CFLAGS=-mno-outline-atomics
        linker=arm64 ;;
    *) echo "Unsupported architecture $arch" >&2; exit 1 ;;
esac
if [ -n "${linker:-}" ]; then
    # On MMU targets a gap after the image may be non-executable.
    sed -i '/^[[:space:]]*\*(\.text)$/i\        FILL(0xffffffff) . += 4096;' \
        "/zephyr/include/zephyr/arch/$linker/scripts/linker.ld"
fi
cmake -GNinja -S "$app" -B /build -DBOARD="$board" -DZEPHYR_MODULES=/cmsis "$@"
cmake --build /build --parallel 4
"$prefix-objcopy" -O binary --gap-fill=0xff --pad-to=$((base + 0x40000)) \
    /build/zephyr/zephyr.elf /firmware.bin
python3 /verify.py "$arch" "$base"
