#!/usr/bin/env bash
# Install the non-CUDA test tools for a local checkout.
set -euo pipefail

die() {
    echo "install.sh: $*" >&2
    exit 1
}

install_packages() {
    local common=(
        ca-certificates curl git make gcc binutils nasm tar unzip
        autoconf automake libtool cmake clang python3 podman passt
    )
    case "$ID" in
        fedora)
            sudo dnf install -y --setopt=install_weak_deps=False "${common[@]}" \
                xz glibc-devel glibc-devel.i686 libgcc.i686 glibc-langpack-en \
                python3-pip python3-devel java-25-openjdk-devel \
                binutils-riscv64-linux-gnu gcc-riscv64-linux-gnu binutils-powerpc64-linux-gnu \
                arm-none-eabi-binutils-cs arm-none-eabi-gcc-cs arm-none-eabi-newlib \
                qemu-user-static-{aarch64,arm,mips,ppc,riscv,x86} perl-interpreter pkgconf-pkg-config \
                mingw64-binutils mingw64-gcc wine shadow-utils
            ;;
        debian|ubuntu)
            sudo apt-get update
            # gcc-multilib conflicts with the RISC-V cross GCC. The 32-bit fixtures
            # use -nostdlib, and the compiler only needs the i386 development headers.
            sudo apt-get install -y --no-install-recommends "${common[@]}" \
                xz-utils libc6-dev libc6-dev-i386 python3-venv python3-dev openjdk-25-jdk-headless \
                binutils-riscv64-linux-gnu gcc-riscv64-linux-gnu libc6-dev-riscv64-cross \
                binutils-powerpc64-linux-gnu binutils-arm-none-eabi gcc-arm-none-eabi \
                libnewlib-arm-none-eabi qemu-user perl pkg-config \
                binutils-mingw-w64-x86-64 gcc-mingw-w64-x86-64 wine wine64 uidmap
            ;;
        *) die "Unsupported distribution: $ID. Use Fedora, Debian or Ubuntu." ;;
    esac
}

download() {
    local url=$1 sha256=$2 output=$3
    curl --fail --location --retry 3 --output "$output" "$url"
    printf '%s  %s\n' "$sha256" "$output" | sha256sum --check
}

install_ghidra() {
    local release=ghidra_12.2_PUBLIC
    if [[ -n ${GHIDRA_HOME:-} ]]; then
        return
    fi
    if [[ -x $HOME/opt/ghidra/support/analyzeHeadless ]] &&
        grep -qx 'application.version=12\.2' "$HOME/opt/ghidra/Ghidra/application.properties"; then
        GHIDRA_HOME=$HOME/opt/ghidra
        return
    fi
    GHIDRA_HOME=$HOME/opt/$release
    if [[ ! -d $GHIDRA_HOME ]]; then
        download "https://github.com/NationalSecurityAgency/ghidra/releases/download/Ghidra_12.2_build/${release}_20261016.zip" \
            2c2cd776db3c1f6a097ba418922378ac3649cadd5e844a6f5f088ae628a7be67 "$tmp/ghidra.zip"
        unzip -q "$tmp/ghidra.zip" -d "$tmp"
        mv "$tmp/$release" "$GHIDRA_HOME"
    fi
}

install_bootlin() {
    local release=$1 sha256=$2
    local sdk=$HOME/opt/$release
    if [[ ! -d $sdk ]]; then
        download "https://toolchains.bootlin.com/downloads/releases/toolchains/${release%%--*}/tarballs/$release.tar.xz" \
            "$sha256" "$tmp/$release.tar.xz"
        tar -xJf "$tmp/$release.tar.xz" -C "$tmp"
        # The PowerPC SDK lists build tools omitted from the release archive.
        local manifest=$tmp/$release/share/buildroot/sdk-relocs file
        if [[ $release == powerpc64-* ]]; then
            while IFS= read -r file; do
                if [[ -f $tmp/$release/$file ]]; then printf '%s\n' "$file"; fi
            done < "$manifest" > "$manifest.tmp"
            mv "$manifest.tmp" "$manifest"
        fi
        "$tmp/$release/relocate-sdk.sh" "$sdk"
        mv "$tmp/$release" "$sdk"
    fi
}

configure_riscv() {
    RISCV64_CC=riscv64-linux-gnu-gcc
    RISCV64_SYSROOT=/usr/riscv64-linux-gnu
    # Fedora's cross GCC can build the freestanding RV32 fixtures but lacks glibc.
    if [[ $ID == fedora ]]; then
        local release=riscv64-lp64d--glibc--stable-2026.08-1
        local sdk=$HOME/opt/$release
        install_bootlin "$release" 5807565bd7af28d6be94d3e1a7da9f40d9a1875c741191a62c4c8024fd9467df
        RISCV64_CC=$sdk/bin/riscv64-linux-gcc
        RISCV64_SYSROOT=$sdk/riscv64-buildroot-linux-gnu/sysroot
    fi
}

configure_powerpc() {
    if [[ -n ${PPC64_ELFV1_CC:-} ]]; then
        return
    fi
    if command -v powerpc64-linux-gnu-gcc >/dev/null &&
        printf '#include <stdio.h>\nint main(void) { return puts("recr") < 0; }\n' |
            powerpc64-linux-gnu-gcc -mabi=elfv1 -static -no-pie -x c - -o "$tmp/ppc64-probe" 2>/dev/null; then
        PPC64_ELFV1_CC=powerpc64-linux-gnu-gcc
        return
    fi
    local release=powerpc64-power8--glibc--stable-2026.08-1
    install_bootlin "$release" 4ae8bd61815a5396ffd193a61e1770f113b7ba15fcc8b3dab83bcfe7eddb5e5e
    PPC64_ELFV1_CC=$HOME/opt/$release/bin/powerpc64-linux-gcc
}

nasm_supported() {
    local version
    version=$(nasm -v | awk '{print $3}')
    printf '%s\n' 2.16.02 "$version" | sort -V -C
}

install_local_tools() {
    python3 -m venv .venv
    .venv/bin/python -m pip install -e '.[test]'
    # The ziglang wheel installs the Python entry point under the name python-zig.
    local zig
    zig=$(.venv/bin/python -c 'import pathlib, ziglang; print(pathlib.Path(ziglang.__file__).with_name("zig"))')
    ln -sfn "$zig" .venv/bin/zig

    # NASM 2.16.01 (Ubuntu 24.04) misencodes PTWRITE.
    if ! PATH="$PWD/.venv/bin:$PATH" nasm_supported; then
        download https://www.nasm.us/pub/nasm/releasebuilds/3.02/nasm-3.02.tar.xz \
            87336eba53b4acfe917424ab5d500d2b0054d9f5148d35c2273ccf2cfb712f0d "$tmp/nasm.tar.xz"
        tar -xJf "$tmp/nasm.tar.xz" -C "$tmp"
        (cd "$tmp/nasm-3.02" && ./configure && make -j4 nasm)
        install -m 755 "$tmp/nasm-3.02/nasm" .venv/bin/nasm
    fi

    mkdir -p "$HOME/opt"
    install_ghidra
    configure_riscv
    configure_powerpc
    write_test_env
}

write_test_env() {
    local jdk=/usr/lib/jvm/java-25-openjdk
    if [[ $ID != fedora ]]; then jdk+=-amd64; fi
    {
        printf 'source %q\n' "$PWD/.venv/bin/activate"
        printf 'export JAVA_HOME=%q GHIDRA_HOME=%q\n' "$jdk" "$GHIDRA_HOME"
        printf 'export PATH="$JAVA_HOME/bin:$PATH"\n'
        printf 'export RISCV64_CC=%q RISCV64_SYSROOT=%q\n' "$RISCV64_CC" "$RISCV64_SYSROOT"
        printf 'export PPC64_ELFV1_CC=%q\n' "$PPC64_ELFV1_CC"
        # Editable wheels can omit the shell data files. Use the checkout
        # directly so regenerated scripts are available on the next activation.
        cat <<'EOF'
if [[ $- == *i* ]]; then
    if [[ -n ${BASH_VERSION:-} ]]; then
        source "$VIRTUAL_ENV/../completions/recr.bash"
        source "$VIRTUAL_ENV/../completions/codezip.bash"
    elif [[ -n ${ZSH_VERSION:-} ]]; then
        fpath=("$VIRTUAL_ENV/../completions" "${fpath[@]}")
        if (( $+functions[compdef] )); then
            autoload -Uz _recr _codezip
            compdef _recr recr
            compdef _codezip codezip
        fi
    fi
fi
EOF
    } > .venv/test-env
}

check_setup() {
    [[ -f .venv/test-env ]] || die "Run ./install.sh first."
    # shellcheck disable=SC1091
    source .venv/test-env
    local tool
    for tool in make git gcc ld ar strip nasm zig javac autoconf automake libtoolize cmake perl pkg-config \
                arm-none-eabi-{as,gcc,ld,objdump} riscv64-linux-gnu-{as,gcc,ld,objdump} \
                powerpc64-linux-gnu-{as,ld} x86_64-w64-mingw32-gcc clang wine podman pasta; do
        command -v "$tool" >/dev/null || die "Missing $tool"
    done
    [[ -x $GHIDRA_HOME/support/analyzeHeadless ]] || die "Missing analyzeHeadless in $GHIDRA_HOME"
    grep -qx 'application.version=12\.2' "$GHIDRA_HOME/Ghidra/application.properties" ||
        die "Expected Ghidra 12.2 in $GHIDRA_HOME"
    [[ -x $JAVA_HOME/bin/javac && $("$JAVA_HOME/bin/javac" -version) =~ ^javac\ 25([.+-]|$) ]] ||
        die "Expected JDK 25 in $JAVA_HOME"
    nasm_supported || die "NASM 2.16.02 or newer is required"
    python -m pip check
    python -c 'import capstone, elftools, pytest, shtab, tree_sitter, tree_sitter_c, unicorn, yaml'
    printf 'Zig '
    zig version
    echo 'Checking native ELF, i386, RV32, Cortex-M3 and PowerPC toolchains'
    printf '#include <stdio.h>\nint main(void) { return puts("recr") < 0; }\n' > "$tmp/probe.c"
    gcc -g -no-pie "$tmp/probe.c" -o "$tmp/probe"
    printf '#include <stdint.h>\nuint32_t _start(void) { return 0; }\n' |
        gcc -m32 -nostdlib -static -x c - -o "$tmp/i386"
    echo 'int _start(void) { return 0; }' |
        riscv64-linux-gnu-gcc -march=rv32imafdc -mabi=ilp32d -nostdlib -static -x c - -o "$tmp/rv32"
    printf '#include <string.h>\nint main(int n, char **s) { return strlen(s[0]); }\n' |
        arm-none-eabi-gcc -mcpu=cortex-m3 -mthumb -mpure-code --specs=nosys.specs -nostartfiles \
            -Wl,-e,main -fno-builtin -x c - -o "$tmp/arm"
    printf '.text\n.globl _start\n_start: blr\n' | powerpc64-linux-gnu-as -a64 -o "$tmp/ppc.o"
    powerpc64-linux-gnu-ld -melf64ppc -o "$tmp/ppc" "$tmp/ppc.o"
    echo 'Checking MinGW and Windows Clang with Control Flow Guard'
    x86_64-w64-mingw32-gcc "$tmp/probe.c" -o "$tmp/probe.exe"
    echo 'int call(int (*fn)(void)) { return fn(); }' |
        clang --target=x86_64-w64-windows-gnu -Xclang -cfguard -c -x c - -o "$tmp/guard.o"
    x86_64-w64-mingw32-gcc -r -nostdlib "$tmp/guard.o" -o "$tmp/linked.o"
    wine --version
    echo 'Checking Podman user namespaces'
    podman unshare true
    python -m test.check_setup "$tmp"
    echo "Test tools verified. Run 'source .venv/test-env' in the checkout."
}

main() {
    [[ $# == 0 || ( $# == 1 && $1 == --check ) ]] || die "Usage: ./install.sh [--check]"
    [[ $(uname -sm) == 'Linux x86_64' ]] || die "Requires x86-64 Linux"
    cd "$(dirname "$0")"
    tmp=$(mktemp -d)
    trap 'rm -rf -- "$tmp"' EXIT
    if [[ $# == 0 ]]; then
        (( EUID != 0 )) || die "Run as your normal user. The script invokes sudo for packages."
        # shellcheck source=/dev/null
        source /etc/os-release
        install_packages
        install_local_tools
    fi
    check_setup
}

if [[ ${BASH_SOURCE[0]} == "$0" ]]; then
    main "$@"
fi
