// Flow-only x86 decode and RISC-V state effects from the SLEIGH tables.
#include "image.slang"
#include "sleigh.slang"

static const uint CALL = 1, RET = 2, BRANCH = 3;
static const uint OP_BRANCH = 1, OP_CBRANCH = 2, OP_BRANCHIND = 4, OP_CALLIND = 8;
static const uint STRAIGHT = 1, CPU = 2, FLOW = 3;
static const uint ABSOLUTE = 0, UNKNOWN_LOCAL = 1, UNKNOWN_NONLOCAL = 2, NONE = 3;

uint eipMask(Window win, uint length, uint size) {
    uint opcode = length - size;
    // XBEGIN rel16 sign-extends without truncating EIP.
    if (opcode >= 2 && win.byteAt(opcode - 2) == 0xc7 && win.byteAt(opcode - 1) == 0xf8)
        return 0xffffffffu;
    for (uint i = 0; i < opcode; ++i) {
        uint b = win.byteAt(i);
        if (b == 0x66) return 0xffff;
        if (b != 0x26 && b != 0x2e && b != 0x36 && b != 0x3e &&
            b != 0x64 && b != 0x65 && b != 0x67 && b != 0xf0 && b != 0xf2 && b != 0xf3) break;
    }
    return size == 2 ? 0xffff : 0xffffffffu;
}

struct Flow {
    uint status;
    uint kind;
    uint kind2;
    uint2 target;
    uint2 target2;
};

Flow decodeFlow(Window win) {
    Flow flow = {0, NONE, NONE, uint2(0), uint2(0)};
    if (win.available == 0) return flow;
    Frame frame;
    int code = resolve(win, false, frame);
    if (code == DEFER) {
        flow.status = CPU;
        return flow;
    }
    uint length = frame.end, type = frame.typeClass;
    if (code != 0 || length == 0 || length > win.available) return flow;
    if (type == 0) {
        flow.status = CPU;
        return flow;
    }
    flow.status = (type >= 4 ? STRAIGHT : FLOW) | (type << 8) | (length << 16);
    if (type == RET) return flow;
    uint2 next = truncateAddress(addressAt(win.start + length));
    if (type != CALL && type != BRANCH) {
        flow.kind = ABSOLUTE;
        flow.target = next;
        return flow;
    }

    bool indirect = type == CALL ? (frame.opcodes & OP_CALLIND) != 0 :
        (frame.opcodes & OP_BRANCHIND) != 0 || (frame.opcodes & (OP_BRANCH | OP_CBRANCH)) == 0;
    uint offset = frame.relative & 0xffff, size = frame.relative >> 16;
    if (indirect || size == 0 || offset + size > win.available) {
        flow.kind = type == CALL ? UNKNOWN_NONLOCAL : UNKNOWN_LOCAL;
        if (type == BRANCH) return flow;
    } else {
        if (size > 4) {
            flow.status = CPU;
            return flow;
        }
        int displacement = signExtend(wordAt(win.start + offset), size * 8);
        uint2 target = addSigned(next, displacement);
        if (args.width == 4) target = uint2(target.x & eipMask(win, length, size), 0);
        flow.kind = ABSOLUTE;
        flow.target = target;
        if (all(next == target)) return flow;
    }
    if (type == CALL || (frame.opcodes & OP_CBRANCH) != 0) {
        flow.kind2 = ABSOLUTE;
        flow.target2 = next;
    }
    return flow;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void decodeRange(uint3 id : SV_DispatchThreadID) {
    uint i = args.first + id.x;
    if (i >= args.count) return;
    Window win = {i, (aux[i >> 2] >> ((i & 3) * 8)) & 255};
    Flow flow = decodeFlow(win);
    result[i] = flow.status;
    result[args.count + i] = flow.kind | (flow.kind2 << 8);
    uint pos = 2 * args.count + i * 4;
    result[pos] = flow.target.x;
    result[pos + 1] = flow.target.y;
    result[pos + 2] = flow.target2.x;
    result[pos + 3] = flow.target2.y;
}

uint stateId(uint word, uint field) {
    uint bits = (field >> 5) & 7;
    return (field >> 8) + ((word >> (field & 31)) & ((1u << bits) - 1));
}

// These encodings are unpacked by isa/riscv/cuda_states.py. Zero asks the
// regular SLEIGH decoder to process a parcel, including any reserved forms.
uint riscvEffect(uint i) {
    uint offset = i * 2;
    uint length;
    uint word = riscvWord(offset, addressAt(offset), length);
    if (length == 0 || (length == 4 && i + 1 == args.count)) return 0;
    if (length == 2 && ((word >> 7) & 31) == 0 &&
        ((word & 0xe003) == 0x4002 ||
         (args.width == 8 && ((word & 0xe003) == 0x6002 || (word & 0xe003) == 0x2001)))) return 0;
    Window win = {offset, length};
    Frame frame;
    if (resolve(win, true, frame) != 0 || frame.end != length) return 0;
    uint recipe = args.recipes + frame.id * 4;
    uint kind = tables[recipe];
    uint write = stateId(word, tables[recipe + 1]);
    uint first = stateId(word, tables[recipe + 2]);
    uint second = stateId(word, tables[recipe + 3]);
    if (first == second) second = 0;
    uint header = length | (kind << 3);
    if (kind == 7) { // returns via ra or t0
        if ((length == 2 && (word == 0x8082 || word == 0x8282)) ||
            (length == 4 && (word == 0x8067 || word == 0x28067))) return header | (write << 6);
        return 0;
    }
    if (kind == 8) { // indirect call
        if (write != 1 && write != 5) return 0;
        uint displacement = length == 4 ? word >> 20 : 0;
        return length | (6 << 3) | (1 << 6) | (uint(write == 5) << 7) | (first << 8) | (displacement << 13);
    }
    if (kind >= 4 && kind <= 6) {
        uint2 displacement;
        if (!riscvTarget(word, length, uint2(0), displacement)) return 0;
        if (kind == 4) return header | (first << 6) | (second << 12) | ((displacement.x & 0x1fff) << 18);
        if (kind == 6) {
            if (write != 1 && write != 5) return 0;
            return header | (uint(write == 5) << 7) | ((displacement.x & 0x1fffff) << 8);
        }
        return header | ((displacement.x & 0x1fffff) << 6);
    }
    return header | (write << 6) | (first << 12) | (second << 18);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void riscvStates(uint3 id : SV_DispatchThreadID) {
    uint i = args.first + id.x;
    if (i < args.count) result[i] = riscvEffect(i);
}
