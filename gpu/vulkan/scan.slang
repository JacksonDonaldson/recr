// Whole-image pointer and direct control-flow scans.
#include "image.slang"

[shader("compute")]
[numthreads(64, 1, 1)]
void checkAddresses(uint3 id : SV_DispatchThreadID) {
    uint i = args.first + id.x;
    if (i >= args.count) return;
    uint span = 0;
    while (span < 15 && mapped(i + span, 0xff)) ++span;
    result[i] = span;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void scanPointers(uint3 id : SV_DispatchThreadID) {
    uint i = args.first + id.x;
    if (i >= args.count) return;
    if (!mapped(i)) return;
    uint low = wordAt(i);
    if (containsTarget(uint2(low, 0))) recordHit(addressAt(i), uint2(low, 0));
    if (args.width == 8 && mapped(i + 4)) {
        uint high = wordAt(i + 4);
        if (high != 0 && containsTarget(uint2(low, high))) recordHit(addressAt(i), uint2(low, high));
    }
}

[shader("compute")]
[numthreads(64, 1, 1)]
void scanRiscv(uint3 id : SV_DispatchThreadID) {
    uint i = args.first + id.x;
    if (i >= args.count) return;
    uint2 address = addressAt(i * 2);
    uint length;
    uint word = riscvWord(i * 2, address, length);
    if (length == 0) return;
    uint2 target;
    if (containsTarget(truncateAddress(addSigned(address, int(length)))) ||
        (riscvTarget(word, length, address, target) && containsTarget(target))) {
        recordHit(address, uint2(word, 0));
    }
}

// Each row carries the original word, length and flow kind, and a full
// XLEN target. Leave unclassified parcels to the host SLEIGH decoder.
static const uint RV_ARITHMETIC = 1, RV_NOP = 2, RV_PC_RELATIVE = 3;
static const uint RV_JUMP = 4, RV_CONDITIONAL = 5, RV_CALL = 6, RV_CALL_INDIRECT = 7;
uint4 riscvFlow(uint offset) {
    uint2 address = addressAt(offset);
    uint length;
    uint word = riscvWord(offset, address, length);
    if (length == 0) return 0;
    uint kind = 0;
    uint2 target;
    if (riscvTarget(word, length, address, target)) {
        if (length == 2) {
            uint op = word >> 13;
            kind = op >= 6 ? RV_CONDITIONAL : op == 1 ? RV_CALL : RV_JUMP;
        } else {
            uint rd = (word >> 7) & 31, funct3 = (word >> 12) & 7;
            bool link = rd == 1 || rd == 5;
            switch (word & 0x7f) {
            case 0x63:
                if (funct3 != 2 && funct3 != 3) kind = RV_CONDITIONAL;
                break;
            case 0x6f:
                kind = link ? RV_CALL : RV_JUMP;
                break;
            case 0x67: // JALR with zero base
                if (funct3 == 0) kind = link ? RV_CALL_INDIRECT : RV_JUMP;
                break;
            }
        }
    } else if (word == 0x13 || word == 1) kind = RV_NOP;
    else if ((word & 0x7f) == 0x17) kind = RV_PC_RELATIVE;
    else if ((word & 0x7f) == 0x37 || (word & 0x707f) == 0x13) kind = RV_ARITHMETIC;
    return uint4(word, length | (kind << 8), target);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void decodeRiscv(uint3 id : SV_DispatchThreadID) {
    uint i = args.first + id.x;
    if (i >= args.count) return;
    uint4 flow = riscvFlow(i * 2);
    [unroll] for (uint j = 0; j < 4; ++j) result[4 * i + j] = flow[j];
}

// ARM result kinds follow the packed rows consumed by the ISAs.
static const uint THUMB_BRANCH = 3, THUMB_CONDITIONAL = 4, THUMB_CALL = 5;
uint3 thumbFlow(uint offset) {
    uint2 address = addressAt(offset);
    if (address.y != 0 || address.x == 0xffffffffu || !mapped(offset, 0xffff)) return 0;
    uint word = wordAt(offset);
    uint first = word & 0xffff;
    uint length = first >= 0xe800 ? 4 : 2;
    int displacement = 0;
    uint kind = 0;
    if (length == 2) {
        word = first;
        if (first == 0x46ff) {
            kind = THUMB_BRANCH;  // MOV PC,PC reads PC + 4.
        } else if ((first & 0xf800) == 0xe000) {
            kind = THUMB_BRANCH;
            displacement = signExtend((first & 0x7ff) << 1, 12);
        } else if ((first & 0xf000) == 0xd000 && (first & 0xf00) < 0xe00) {
            kind = THUMB_CONDITIONAL;
            displacement = signExtend((first & 0xff) << 1, 9);
        } else if ((first & 0xf500) == 0xb100) {
            kind = THUMB_CONDITIONAL;
            displacement = int(((first >> 3) & 0x40) | ((first >> 2) & 0x3e));
        } else if (first >= 0x2000 && first < 0x4000) {
            kind = 1;
        } else if (first == 0xbf00) kind = 2;
    } else {
        if (address.x > 0xfffffffcu || !mapped(offset)) return 0;
        if ((first & 0xf800) == 0xf000) {
            uint second = word >> 16;
            uint opcode = second & 0xd000;
            if (opcode == 0x9000 || opcode == 0xd000) {
                kind = opcode == 0xd000 ? THUMB_CALL : THUMB_BRANCH;
                uint s = (first >> 10) & 1;
                uint i1 = 1 ^ ((second >> 13) & 1) ^ s;
                uint i2 = 1 ^ ((second >> 11) & 1) ^ s;
                displacement = signExtend((s << 24) | (i1 << 23) | (i2 << 22) |
                                          ((first & 0x3ff) << 12) | ((second & 0x7ff) << 1), 25);
            } else if (opcode == 0x8000 && (first & 0x3c0) < 0x380) {
                kind = THUMB_CONDITIONAL;
                displacement = signExtend(((first & 0x400) << 10) | ((second & 0x800) << 8) |
                                          ((second & 0x2000) << 5) | ((first & 0x3f) << 12) |
                                          ((second & 0x7ff) << 1), 21);
            }
        }
    }
    return uint3(word, length | (kind << 8), address.x + 4 + uint(displacement));
}

[shader("compute")]
[numthreads(64, 1, 1)]
void decodeThumb(uint3 id : SV_DispatchThreadID) {
    uint i = args.first + id.x;
    if (i >= args.count) return;
    uint3 flow = thumbFlow(i * 2);
    result[3 * i] = flow.x;
    result[3 * i + 1] = flow.y;
    result[3 * i + 2] = flow.z;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void scanThumb(uint3 id : SV_DispatchThreadID) {
    uint i = args.first + id.x;
    if (i >= args.count) return;
    uint2 address = addressAt(i * 2);
    uint3 flow = thumbFlow(i * 2);
    uint kind = flow.y >> 8;
    uint next = address.x + (flow.y & 255);
    if ((kind >= THUMB_BRANCH && containsTarget(uint2(flow.z, 0))) ||
        ((kind == THUMB_CONDITIONAL || next < address.x) && containsTarget(uint2(next, 0)))) {
        recordHit(address, uint2(flow.x, 0));
    }
}

static const uint A32_BRANCH = 4, A32_CONDITIONAL = 5, A32_CALL = 6;
uint4 a32Flow(uint offset) {
    uint2 address = addressAt(offset);
    if (address.y != 0 || !mapped(offset)) return 0;
    uint word = wordAt(offset);
    if ((word & 0x0e000000) != 0x0a000000) return uint4(word, 1, 0, 0);
    uint cond = word >> 28;
    uint target = address.x + 8 + uint(signExtend(word & 0xffffff, 24) * 4);
    // With cond=1111, bit 24 is BLX's H bit instead of the link flag.
    if (cond == 15) target += (word >> 23) & 2;
    uint kind = cond == 15 || (word & 0x01000000) != 0 ? A32_CALL :
                cond < 14 ? A32_CONDITIONAL : A32_BRANCH;
    return uint4(word, kind, target, 0);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void decodeA32(uint3 id : SV_DispatchThreadID) {
    uint i = args.first + id.x;
    if (i >= args.count) return;
    uint4 flow = a32Flow(i * 4);
    [unroll] for (uint j = 0; j < 4; ++j) result[4 * i + j] = flow[j];
}

[shader("compute")]
[numthreads(64, 1, 1)]
void scanA32(uint3 id : SV_DispatchThreadID) {
    uint i = args.first + id.x;
    if (i >= args.count) return;
    uint4 flow = a32Flow(i * 4);
    if (flow.y == 0) return;
    uint2 address = addressAt(i * 4);
    // ADR to PC uses a rotated immediate and can switch to Thumb. Let
    // the host resolve these rare A8.8.12 targets and check state bits.
    uint adr = flow.x & 0x0ffff000;
    bool adrPc = flow.x >> 28 != 15 && (adr == 0x028ff000 || adr == 0x024ff000);
    // For B9.3.20 the host checks the opcode, operands, carry and restored state.
    bool exceptionImmediate = flow.x >> 28 != 15 && (flow.x & 0x0e10f000) == 0x0210f000;
    bool exceptionRegister = flow.x >> 28 != 15 && (flow.x & 0x0e10f010) == 0x0010f000;
    // A predicated write to PC can also be an indirect branch. Capstone
    // checks these candidates before the host reports their fallthrough.
    if (adrPc || exceptionImmediate || exceptionRegister || (flow.y >= A32_BRANCH && containsTarget(flow.zw)) ||
        (flow.x >> 28 < 14 && containsTarget(uint2(address.x + 4, 0)))) {
        recordHit(address, uint2(flow.x, 0));
    }
}

static const uint A64_BRANCH = 4, A64_CONDITIONAL = 5, A64_CALL = 6;
uint4 a64Flow(uint offset) {
    if (!mapped(offset)) return 0;
    uint word = wordAt(offset);
    uint kind = 1;
    int displacement = 0;
    if ((word & 0x7c000000) == 0x14000000) {
        kind = (word & 0x80000000u) != 0 ? A64_CALL : A64_BRANCH;
        displacement = signExtend(word & 0x03ffffff, 26) * 4;
    } else if ((word & 0xff000000u) == 0x54000000 || (word & 0x7e000000) == 0x34000000) {
        kind = word >> 24 == 0x54 && (word & 14) == 14 ? A64_BRANCH : A64_CONDITIONAL;
        displacement = signExtend((word >> 5) & 0x7ffff, 19) * 4;
    } else if ((word & 0x7e000000) == 0x36000000) {
        kind = A64_CONDITIONAL;
        displacement = signExtend((word >> 5) & 0x3fff, 14) * 4;
    } else if (word == 0xd503201fu) kind = 3;
    else if ((word & 0x1f800000) == 0x11000000) kind = 2;
    return uint4(word, kind, addSigned(addressAt(offset), displacement));
}

[shader("compute")]
[numthreads(64, 1, 1)]
void decodeA64(uint3 id : SV_DispatchThreadID) {
    uint i = args.first + id.x;
    if (i >= args.count) return;
    uint4 flow = a64Flow(i * 4);
    [unroll] for (uint j = 0; j < 4; ++j) result[4 * i + j] = flow[j];
}

[shader("compute")]
[numthreads(64, 1, 1)]
void scanA64(uint3 id : SV_DispatchThreadID) {
    uint i = args.first + id.x;
    if (i >= args.count) return;
    uint2 address = addressAt(i * 4);
    uint4 flow = a64Flow(i * 4);
    if ((flow.y >= A64_BRANCH && containsTarget(flow.zw)) ||
        (flow.y == A64_CONDITIONAL && containsTarget(addSigned(address, 4)))) {
        recordHit(address, uint2(flow.x, 0));
    }
}
