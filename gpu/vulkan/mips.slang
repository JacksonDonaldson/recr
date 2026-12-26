// Classic delay-slot transfers. The host validates operands and slot contents.
#include "image.slang"

uint mipsWord(uint offset) {
    uint word = wordAt(offset);
    if (args.root == 0) return word;
    word = ((word & 0x00ff00ff) << 8) | ((word >> 8) & 0x00ff00ff);
    return (word << 16) | (word >> 16);
}

bool mayTransfer(uint word) {
    uint op = word >> 26;
    uint fn = word & 63;
    return (op >= 1 && op <= 7) || (op >= 16 && op <= 23) || op == 29 ||
           (op == 28 && fn == 63) || // SDBBP
           (op == 0 && (fn == 8 || fn == 9 || fn == 12 || fn == 13));
}

[shader("compute")]
[numthreads(64, 1, 1)]
void decodeMips(uint3 id : SV_DispatchThreadID) {
    uint i = args.first + id.x;
    if (i >= args.count) return;
    uint word = mipsWord(i * 4);
    result[2 * i] = word;
    result[2 * i + 1] = !mapped(i * 4) ? 0 : (mayTransfer(word) ? 2 : 1);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void scanMips(uint3 id : SV_DispatchThreadID) {
    uint i = args.first + id.x;
    if (i >= args.count || !mapped(i * 4)) return;
    uint word = mipsWord(i * 4);
    if (!mayTransfer(word)) return;
    uint op = word >> 26;
    uint2 address = addressAt(i * 4);
    uint2 pc = truncateAddress(addSigned(address, 4));
    uint2 dest = pc;
    if (op == 2 || op == 3 || op == 29) {
        dest.x = (pc.x & 0xf0000000) | ((word << 2) & 0x0ffffffc);
    } else if (op != 0) {
        dest = truncateAddress(addSigned(pc, signExtend(word & 0xffff, 16) * 4));
    }
    if (containsTarget(dest) || containsTarget(truncateAddress(addSigned(pc, 4))))
        recordHit(address, uint2(word, 0));
}
