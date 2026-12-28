// Power ISA words and pointer readings in target byte order.
#include "image.slang"

uint swapBytes(uint value) {
    value = ((value & 0x00ff00ff) << 8) | ((value >> 8) & 0x00ff00ff);
    return (value << 16) | (value >> 16);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void scanPointersBE(uint3 id : SV_DispatchThreadID) {
    uint i = args.first + id.x;
    if (i >= args.count) return;
    if (!mapped(i)) return;
    uint first = swapBytes(wordAt(i));
    uint2 narrow = uint2(first, 0);
    if (containsTarget(narrow)) recordHit(addressAt(i), narrow);
    if (args.width == 8 && mapped(i + 4)) {
        uint2 wide = uint2(swapBytes(wordAt(i + 4)), first);
        if (any(wide != narrow) && containsTarget(wide)) recordHit(addressAt(i), wide);
    }
}

uint ppcWord(uint offset) {
    // PowerPC uses the SLEIGH root slot for the big-endian flag.
    uint word = wordAt(offset);
    return args.root != 0 ? swapBytes(word) : word;
}

bool mayTransfer(uint word) {
    uint op = word >> 26, xo = (word >> 1) & 1023;
    return op == 1 || op == 2 || op == 3 || op == 16 || op == 17 || op == 18 ||
           (op == 19 && ((word & 62) == 4 || xo == 16 || xo == 18 || xo == 82 ||
                          xo == 146 || xo == 274 || xo == 306 || xo == 528 || xo == 560)) ||
           (op == 31 && (xo == 4 || xo == 68 || xo == 690 || xo == 754));
}

[shader("compute")]
[numthreads(64, 1, 1)]
void decodePpc(uint3 id : SV_DispatchThreadID) {
    uint i = args.first + id.x;
    if (i >= args.count) return;
    uint word = ppcWord(i * 4);
    result[2 * i] = word;
    // Defer operand and instruction validity to the host decoder.
    result[2 * i + 1] = !mapped(i * 4) ? 0 : (mayTransfer(word) ? 2 : 1);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void scanPpc(uint3 id : SV_DispatchThreadID) {
    uint i = args.first + id.x;
    if (i >= args.count) return;
    if (!mapped(i * 4)) return;
    uint word = ppcWord(i * 4);
    if (!mayTransfer(word)) return;
    uint2 address = addressAt(i * 4);
    uint op = word >> 26;
    if (op == 16 || op == 18) {
        int displacement = signExtend(word & ~3u, op == 18 ? 26 : 16);
        uint2 base = (word & 2) != 0 ? uint2(0) : address;
        if (containsTarget(truncateAddress(addSigned(base, displacement)))) {
            recordHit(address, uint2(word, 0));
            return;
        }
    }
    // Conditional branches (including BCLR/BCCTR) can reference the next
    // word. Include wrapped continuations of calls and traps as well.
    uint2 following = truncateAddress(addSigned(address, op == 1 ? 8 : 4));
    if ((op == 16 || op == 19 || less(following, address)) && containsTarget(following))
        recordHit(address, uint2(word, 0));
}
