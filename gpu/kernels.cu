// GPU backend for codezip's whole-image scan.
//
// The SLEIGH resolution algorithm is table-driven: a decision tree picks a
// constructor by byte/context patterns, then the constructor's operands are
// laid out and nested subtables are resolved recursively.  Everything needed
// for an instruction's length, type, and control-flow targets is therefore
// data, which lets the same algorithm run one thread per address.
//
// This file also holds the address-checking kernel, which reports how many
// contiguous mapped bytes follow each address.

#include <cuda_runtime.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

// Frames beyond this depth are handed back to the Python resolver.  The x86-64
// specification nests at most 11 deep on real code.
#define MAX_DEPTH 12
#define MAX_OPERANDS 16
#define MAX_ESTACK 16

// x86-64 instructions are at most 15 bytes.  The CPU decoder reads at most
// this many bytes, so the window and the mapped-byte check must agree.
#define MAX_INSTRUCTION_LENGTH 15

enum { P_INSTR = 0, P_CTX = 1, P_COMBINE = 2, P_OR = 3 };

enum {
    E_CONST = 0,
    E_TOKEN,
    E_CONTEXT,
    E_ZERO,
    E_OPERAND,
    E_NEG,
    E_NOT,
    E_ADD,
    E_SUB,
    E_MUL,
    E_LSHIFT,
    E_RSHIFT,
    E_AND,
    E_OR,
    E_XOR,
    E_DIV,
};

// Instruction classes.  Keep in sync with ``gpu/tables.py``.
enum {
    TYPE_NONE = 0,
    TYPE_CALL = 1,
    TYPE_RET = 2,
    TYPE_BRANCH = 3,
    TYPE_NOP = 4,
    TYPE_ARITHMETIC = 5,
};

enum {
    OPCODE_BRANCH = 1 << 0,
    OPCODE_CBRANCH = 1 << 1,
    OPCODE_BRANCHIND = 1 << 2,
    OPCODE_CALLIND = 1 << 3,
};

enum {
    KIND_ABSOLUTE = 0,
    KIND_UNK_LOCAL = 1,
    KIND_UNK_NONLOCAL = 2,
    KIND_NONE = 3,
};

enum {
    STATUS_UNDECODED = 0,
    STATUS_STRAIGHT = 1,
    STATUS_DEFER = 2,
    STATUS_FLOW = 3,
};

// Header element indices into the int32 table blob.
enum {
    H_MAGIC = 0,
    H_NODES,
    H_PAIRS,
    H_PCHILD,
    H_NCHILD,
    H_PATTERNS,
    H_BLOCKS,
    H_WORDS,
    H_CTORS,
    H_OPERANDS,
    H_CTX,
    H_INSTRS,
    H_SUBTABLES,
    H_BUILD,
    H_ROOT,
    H_LEN,
};

// Strides of each section, in int32 elements.
#define NODE_STRIDE 7
#define PAIR_STRIDE 2
#define PATTERN_STRIDE 4
#define BLOCK_STRIDE 4
#define WORD_STRIDE 2
#define CTOR_STRIDE 9
#define OPERAND_STRIDE 6
#define CTX_STRIDE 4
#define INSTR_STRIDE 9
#define SUBTABLE_STRIDE 3

struct Seg {
    int64_t va;
    int64_t file_offset;
    int64_t file_size;
    int64_t mem_size;
};

struct Env {
    const int32_t *tables;
    const Seg *segs;
    int nsegs;
    const uint8_t *image;
    int64_t image_len;
    const uint8_t *win;
    uint64_t context;
    bool ordered_segments;
};

struct Frame {
    int32_t ctor;
    int32_t base_offset;
    uint64_t context;
    int32_t next;
    int32_t type_class;
    int32_t first_child_type;
    int32_t has_rel;
    int32_t rel_off;
    int32_t rel_size;
    uint32_t opcode_mask;
    int16_t off[MAX_OPERANDS];
    int16_t len[MAX_OPERANDS];
};

struct Resolution {
    int constructor;
    int length;
    int type_class;
    int has_rel;
    int rel_off;
    int rel_size;
    uint32_t opcode_mask;
};

__device__ __forceinline__ const int32_t *section(const int32_t *t, int index) {
    return t + t[index];
}

// ---------------------------------------------------------------- primitives

__device__ __forceinline__ uint32_t win_be4(const uint8_t *win, int pos) {
    uint32_t value = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        int p = pos + i;
        uint32_t byte =
            (p >= 0 && p < MAX_INSTRUCTION_LENGTH) ? (uint32_t)win[p] : 0u;
        value = (value << 8) | byte;
    }
    return value;
}

__device__ __forceinline__ uint32_t win_bits(
    const uint8_t *win, int startbit, int size
) {
    int byte_offset = startbit >> 3;
    int bit_offset = startbit & 7;
    int byte_count = ((bit_offset + size - 1) >> 3) + 1;
    uint32_t raw = 0;
    for (int i = 0; i < byte_count; ++i) {
        int p = byte_offset + i;
        uint32_t byte =
            (p >= 0 && p < MAX_INSTRUCTION_LENGTH) ? (uint32_t)win[p] : 0u;
        raw = (raw << 8) | byte;
    }
    uint32_t value = raw << (8 * (4 - byte_count) + bit_offset);
    value >>= (32 - size);
    return value & ((size >= 32) ? 0xFFFFFFFFu : ((1u << size) - 1u));
}

__device__ __forceinline__ uint64_t ctx_bits(
    uint64_t context, int startbit, int size
) {
    if (size <= 0) {
        return 0;
    }
    if (size >= 64) {
        return context >> (64 - startbit);
    }
    return (context >> (64 - startbit - size)) & ((1ull << size) - 1ull);
}

__device__ __forceinline__ uint32_t ctx_bytes(
    uint64_t context, int byte_start, int count
) {
    uint32_t words[2] = {
        (uint32_t)((context >> 32) & 0xFFFFFFFFu),
        (uint32_t)(context & 0xFFFFFFFFu),
    };
    int int_start = byte_start >> 2;
    if (int_start < 0 || int_start >= 2) {
        return 0;
    }
    uint32_t value = words[int_start];
    int byte_offset = byte_start & 3;
    int unused = 4 - count;
    if (byte_offset > 0) {
        value = (value << (byte_offset * 8)) & 0xFFFFFFFFu;
    }
    if (unused > 0) {
        value >>= (unused * 8);
    }
    int remaining = count - 4 + byte_offset;
    if (remaining > 0 && int_start + 1 < 2) {
        uint32_t second = words[int_start + 1];
        int unused_second = 4 - remaining;
        if (unused_second > 0) {
            second >>= (unused_second * 8);
        }
        value |= second;
    }
    return value;
}

__device__ __forceinline__ uint64_t byte_swap(uint64_t value, int size) {
    uint64_t result = 0;
    for (int i = 0; i < size; ++i) {
        result = (result << 8) | (value & 0xFFu);
        value >>= 8;
    }
    return result;
}

// ------------------------------------------------------------ pattern match

__device__ __forceinline__ bool match_block_instr(
    const int32_t *t, int block, const uint8_t *win, int base_offset
) {
    const int32_t *b = section(t, H_BLOCKS) + block * BLOCK_STRIDE;
    int nonzerosize = b[3];
    if (nonzerosize <= 0) {
        return nonzerosize == 0;
    }
    const int32_t *words = section(t, H_WORDS) + b[1] * WORD_STRIDE;
    int count = b[2];
    int offset = base_offset + b[0];
    for (int i = 0; i < count; ++i) {
        if ((win_be4(win, offset) & (uint32_t)words[2 * i]) !=
            (uint32_t)words[2 * i + 1]) {
            return false;
        }
        offset += 4;
    }
    return true;
}

__device__ __forceinline__ bool match_block_ctx(
    const int32_t *t, int block, uint64_t context
) {
    const int32_t *b = section(t, H_BLOCKS) + block * BLOCK_STRIDE;
    int nonzerosize = b[3];
    if (nonzerosize <= 0) {
        return nonzerosize == 0;
    }
    const int32_t *words = section(t, H_WORDS) + b[1] * WORD_STRIDE;
    int count = b[2];
    int offset = b[0];
    for (int i = 0; i < count; ++i) {
        if ((ctx_bytes(context, offset, 4) & (uint32_t)words[2 * i]) !=
            (uint32_t)words[2 * i + 1]) {
            return false;
        }
        offset += 4;
    }
    return true;
}

__device__ bool match_pattern(
    const int32_t *t,
    int pattern,
    const uint8_t *win,
    uint64_t context,
    int base_offset
) {
    const int32_t *p = section(t, H_PATTERNS) + pattern * PATTERN_STRIDE;
    int kind = p[0];
    if (kind == P_INSTR) {
        return match_block_instr(t, p[1], win, base_offset);
    }
    if (kind == P_CTX) {
        return match_block_ctx(t, p[1], context);
    }
    const int32_t *children = section(t, H_PCHILD) + p[2];
    int count = p[3];
    if (kind == P_COMBINE) {
        for (int i = 0; i < count; ++i) {
            if (!match_pattern(t, children[i], win, context, base_offset)) {
                return false;
            }
        }
        return true;
    }
    if (kind == P_OR) {
        for (int i = 0; i < count; ++i) {
            if (match_pattern(t, children[i], win, context, base_offset)) {
                return true;
            }
        }
        return false;
    }
    return false;
}

__device__ int resolve_decision(
    const int32_t *t,
    int node,
    const uint8_t *win,
    uint64_t context,
    int base_offset
) {
    for (;;) {
        const int32_t *n = section(t, H_NODES) + node * NODE_STRIDE;
        int bitsize = n[1];
        if (bitsize == 0) {
            const int32_t *pairs = section(t, H_PAIRS) + n[5] * PAIR_STRIDE;
            int count = n[6];
            for (int i = 0; i < count; ++i) {
                if (match_pattern(
                        t, pairs[2 * i], win, context, base_offset)) {
                    return pairs[2 * i + 1];
                }
            }
            return -1;
        }
        uint32_t value = n[2] ? (uint32_t)ctx_bits(context, n[0], bitsize)
                              : win_bits(win, base_offset * 8 + n[0], bitsize);
        if ((int)value >= n[4]) {
            return -1;
        }
        node = section(t, H_NCHILD)[n[3] + (int)value];
    }
}

// ------------------------------------------------------------ expressions

__device__ bool eval_expr(
    const Env *env,
    int start,
    int ctor,
    const int16_t *op_off,
    uint32_t *seen,
    int base_offset,
    int64_t *out
);

__device__ bool operand_ref(
    const Env *env,
    int ctor,
    const int16_t *op_off,
    int index,
    uint32_t *seen,
    int64_t *out
) {
    const int32_t *t = env->tables;
    const int32_t *c = section(t, H_CTORS) + ctor * CTOR_STRIDE;
    int count = c[2];
    if (index < 0 || index >= count || index >= 32) {
        return false;
    }
    uint32_t bit = 1u << index;
    if (*seen & bit) {
        return false;
    }
    *seen |= bit;
    const int32_t *op =
        section(t, H_OPERANDS) + (c[1] + index) * OPERAND_STRIDE;
    int definition = op[4];
    if (definition < 0) {
        return false;
    }
    return eval_expr(
        env, definition, ctor, op_off, seen, op_off[index], out
    );
}

__device__ bool eval_expr(
    const Env *env,
    int start,
    int ctor,
    const int16_t *op_off,
    uint32_t *seen,
    int base_offset,
    int64_t *out
) {
    const int32_t *t = env->tables;
    const int32_t *program = section(t, H_INSTRS) + start;
    int count = program[0];
    const int32_t *ins = program + 1;
    int64_t stack[MAX_ESTACK];
    int sp = 0;

    for (int i = 0; i < count; ++i) {
        const int32_t *op = ins + i * INSTR_STRIDE;
        int kind = op[0];
        switch (kind) {
        case E_CONST:
            stack[sp++] = ((int64_t)op[2] << 32) | (uint32_t)op[1];
            break;
        case E_TOKEN: {
            int bigendian = op[1];
            int signbit = op[2];
            int startbit = op[3];
            int endbit = op[4];
            int bytestart = op[5];
            int byteend = op[6];
            int shift = op[7];
            int size = byteend - bytestart + 1;
            uint64_t value = 0;
            int remaining = size;
            int position = base_offset + bytestart;
            while (remaining >= 4) {
                value = (value << 32) | win_be4(env->win, position);
                position += 4;
                remaining -= 4;
            }
            if (remaining > 0) {
                uint32_t chunk = 0;
                for (int k = 0; k < remaining; ++k) {
                    int q = position + k;
                    uint32_t byte = (q >= 0 && q < MAX_INSTRUCTION_LENGTH)
                                        ? (uint32_t)env->win[q]
                                        : 0u;
                    chunk = (chunk << 8) | byte;
                }
                value = (value << (8 * remaining)) | chunk;
            }
            if (!bigendian) {
                value = byte_swap(value, size);
            }
            value >>= shift;
            int bits = endbit - startbit + 1;
            uint64_t mask = (bits >= 64) ? ~0ull : ((1ull << bits) - 1ull);
            value &= mask;
            int64_t signed_value = (int64_t)value;
            if (signbit && bits > 0 && bits < 64 &&
                (value & (1ull << (bits - 1)))) {
                signed_value -= (int64_t)(1ull << bits);
            }
            stack[sp++] = signed_value;
            break;
        }
        case E_CONTEXT: {
            int signbit = op[1];
            int startbit = op[2];
            int endbit = op[3];
            int bits = endbit - startbit + 1;
            uint64_t value = ctx_bits(env->context, startbit, bits);
            int64_t signed_value = (int64_t)value;
            if (signbit && bits > 0 && bits < 64 &&
                (value & (1ull << (bits - 1)))) {
                signed_value -= (int64_t)(1ull << bits);
            }
            stack[sp++] = signed_value;
            break;
        }
        case E_ZERO:
            stack[sp++] = 0;
            break;
        case E_OPERAND: {
            uint32_t local = 0;
            uint32_t *shared = seen ? seen : &local;
            int64_t value;
            if (!operand_ref(env, ctor, op_off, op[1], shared, &value)) {
                return false;
            }
            stack[sp++] = value;
            break;
        }
        case E_NEG:
            stack[sp - 1] = -stack[sp - 1];
            break;
        case E_NOT:
            stack[sp - 1] = ~stack[sp - 1];
            break;
        default: {
            int64_t rhs = stack[--sp];
            int64_t lhs = stack[sp - 1];
            int64_t result;
            switch (kind) {
            case E_ADD:
                result = lhs + rhs;
                break;
            case E_SUB:
                result = lhs - rhs;
                break;
            case E_MUL:
                result = lhs * rhs;
                break;
            case E_LSHIFT:
                result = lhs << rhs;
                break;
            case E_RSHIFT:
                result = lhs >> rhs;
                break;
            case E_AND:
                result = lhs & rhs;
                break;
            case E_OR:
                result = lhs | rhs;
                break;
            case E_XOR:
                result = lhs ^ rhs;
                break;
            case E_DIV: {
                if (rhs == 0) {
                    return false;
                }
                result = lhs / rhs;
                if ((lhs % rhs != 0) && ((lhs < 0) != (rhs < 0))) {
                    result -= 1;
                }
                break;
            }
            default:
                return false;
            }
            stack[sp - 1] = result;
            break;
        }
        }
        if (sp < 0 || sp > MAX_ESTACK) {
            return false;
        }
    }
    if (sp != 1) {
        return false;
    }
    *out = stack[0];
    return true;
}

// --------------------------------------------------------------- resolution

// Returns 0 on success, 1 when the address cannot be decoded, and 2 when the
// frame needs the Python resolver (depth or operand-count limit).
__device__ int start_frame(
    const Env *env_in,
    Frame *frame,
    int subtable,
    int base_offset,
    uint64_t context,
    int depth
) {
    Env local = *env_in;
    local.context = context;
    const Env *env = &local;
    const int32_t *t = env->tables;
    if (depth > 64) {
        return 1;
    }
    const int32_t *st = section(t, H_SUBTABLES) + subtable * SUBTABLE_STRIDE;
    int node = st[0];
    if (node < 0) {
        return 1;
    }
    int constructor_id =
        resolve_decision(t, node, env->win, context, base_offset);
    if (constructor_id < 0 || constructor_id >= st[2]) {
        return 1;
    }
    int ctor = st[1] + constructor_id;
    const int32_t *c = section(t, H_CTORS) + ctor * CTOR_STRIDE;
    int count = c[2];
    if (count > MAX_OPERANDS) {
        return 2;
    }

    const int32_t *ops = section(t, H_OPERANDS) + c[1] * OPERAND_STRIDE;
    for (int i = 0; i < count; ++i) {
        const int32_t *op = ops + i * OPERAND_STRIDE;
        int offset;
        if (op[0] < 0) {
            offset = base_offset + op[1];
        } else {
            if (op[0] >= i) {
                return 2;
            }
            offset = frame->off[op[0]] + frame->len[op[0]];
        }
        if (offset < 0 || offset > 30000) {
            return 2;
        }
        frame->off[i] = (int16_t)offset;
        frame->len[i] = (int16_t)op[2];
    }

    int ctxop_base = c[3];
    int ctxop_count = c[4];
    for (int i = 0; i < ctxop_count; ++i) {
        const int32_t *co =
            section(t, H_CTX) + (ctxop_base + i) * CTX_STRIDE;
        int word = co[0];
        int shift = co[1];
        if (word < 0 || word > 1 || shift < 0 || shift > 63) {
            return 2;
        }
        int64_t value;
        if (!eval_expr(
                env, co[3], ctor, frame->off, nullptr, base_offset, &value)) {
            continue;
        }
        uint32_t mask = (uint32_t)co[2];
        int word_shift = 32 * (1 - word);
        uint64_t shifted_mask = ((uint64_t)mask) << word_shift;
        context &= ~shifted_mask;
        context |= ((((uint64_t)value << shift) & (uint64_t)mask)
                    << word_shift);
    }

    frame->ctor = ctor;
    frame->base_offset = base_offset;
    frame->context = context;
    frame->next = 0;
    frame->type_class = c[5];
    frame->first_child_type = 0;
    frame->has_rel = 0;
    frame->rel_off = 0;
    frame->rel_size = 0;
    frame->opcode_mask = (uint32_t)c[6];
    return 0;
}

__device__ bool is_build_operand(
    const int32_t *t, int ctor, int operand_index
) {
    const int32_t *c = section(t, H_CTORS) + ctor * CTOR_STRIDE;
    const int32_t *children = section(t, H_BUILD) + c[7];
    int count = c[8];
    for (int i = 0; i < count; ++i) {
        if (children[i] == operand_index) {
            return true;
        }
    }
    return false;
}

// Keep one resolver body for the flow and state kernels. Inlining it into
// both duplicates the decision-tree interpreter in the initial CUDA build.
// Returns 0 on success, 1 when undecodable, 2 when the address needs Python.
__device__ __noinline__ int resolve_full(
    const Env *env, int root, uint64_t context, Resolution *out, int recipes = -1
) {
    const int32_t *t = env->tables;
    Frame stack[MAX_DEPTH];
    int sp = 0;
    int status = start_frame(env, &stack[0], root, 0, context, 0);
    if (status != 0) {
        return status;
    }
    if (recipes >= 0 && !t[recipes + stack[0].ctor * 4]) {
        return 2;
    }

    for (;;) {
        Frame *frame = &stack[sp];
        const int32_t *c =
            section(t, H_CTORS) + frame->ctor * CTOR_STRIDE;
        int count = c[2];
        if (frame->next < count) {
            int i = frame->next++;
            const int32_t *op =
                section(t, H_OPERANDS) + (c[1] + i) * OPERAND_STRIDE;

            int next_info = op[5];
            if (next_info >= 0 && !frame->has_rel) {
                int index = next_info >> 1;
                if (index < count) {
                    frame->has_rel = 1;
                    frame->rel_off = frame->off[index];
                    frame->rel_size = frame->len[index];
                }
            }

            int base = op[0];
            if (base >= 0) {
                int offset = frame->off[base] + frame->len[base];
                if (offset < 0 || offset > 30000) {
                    return 2;
                }
                frame->off[i] = (int16_t)offset;
            }
            int subsym = op[3];
            if (subsym >= 0) {
                if (sp + 1 >= MAX_DEPTH) {
                    return 2;
                }
                int result = start_frame(
                    env,
                    &stack[sp + 1],
                    subsym,
                    frame->off[i],
                    frame->context,
                    sp + 1
                );
                if (result != 0) {
                    return result;
                }
                ++sp;
            }
            continue;
        }

        int length = c[0] + frame->base_offset;
        for (int i = 0; i < count; ++i) {
            int candidate = frame->off[i] + frame->len[i];
            if (candidate > length) {
                length = candidate;
            }
        }
        length -= frame->base_offset;
        if (frame->type_class == 0) {
            frame->type_class = frame->first_child_type;
        }

        --sp;
        if (sp < 0) {
            out->constructor = frame->ctor;
            out->length = length;
            out->type_class = frame->type_class;
            out->has_rel = frame->has_rel;
            out->rel_off = frame->rel_off;
            out->rel_size = frame->rel_size;
            out->opcode_mask = frame->opcode_mask;
            return 0;
        }

        Frame *parent = &stack[sp];
        int finished = parent->next - 1;
        parent->len[finished] = (int16_t)length;
        if (parent->type_class == 0 && parent->first_child_type == 0 &&
            frame->type_class != 0) {
            parent->first_child_type = frame->type_class;
        }
        if (!parent->has_rel && frame->has_rel) {
            parent->has_rel = 1;
            parent->rel_off = frame->rel_off;
            parent->rel_size = frame->rel_size;
        }
        if (is_build_operand(t, parent->ctor, finished)) {
            parent->opcode_mask |= frame->opcode_mask;
        }
    }
}

// -------------------------------------------------------------- flow targets

// Returns the target of a relative branch, or 0 when there is none.
__device__ bool relative_target(
    const Resolution *res,
    const uint8_t *win,
    int available,
    int64_t address,
    int pointer_size,
    int64_t *out
) {
    if (!res->has_rel) {
        return false;
    }
    int offset = res->rel_off;
    int size = res->rel_size;
    if (size <= 0 || size > 8 || offset < 0 || offset + size > available) {
        return false;
    }
    uint64_t displacement = 0;
    for (int i = size - 1; i >= 0; --i) {
        displacement = (displacement << 8) | win[offset + i];
    }
    int bits = size * 8;
    if (bits < 64 && (displacement & (1ull << (bits - 1)))) {
        displacement -= (1ull << bits);
    }
    // A forward branch can cross bit 63. Preserve its bits for _flow_from.
    uint64_t target = (uint64_t)address + res->length + displacement;
    if (pointer_size == 4 && offset >= 2 && win[offset - 2] == 0xC7 && win[offset - 1] == 0xF8) {
        // XBEGIN rel16 sign-extends its displacement without narrowing EIP.
        target &= UINT32_MAX;
    } else if (pointer_size == 4) {
        uint32_t mask = size == 2 ? UINT16_MAX : UINT32_MAX;
        for (int i = 0; i < offset; ++i) {
            uint8_t byte = win[i];
            if (byte == 0x66) {
                mask = UINT16_MAX;
                break;
            }
            if (byte != 0x26 && byte != 0x2E && byte != 0x36 && byte != 0x3E &&
                byte != 0x64 && byte != 0x65 && byte != 0x67 &&
                byte != 0xF0 && byte != 0xF2 && byte != 0xF3) {
                break;
            }
        }
        target &= mask;
    }
    memcpy(out, &target, sizeof(target));
    return true;
}

// Mirrors ``SlaSpec.flow_targets``.  Returns the number of targets written.
__device__ int build_flows(
    const Resolution *res,
    const uint8_t *win,
    int available,
    int64_t address,
    int pointer_size,
    int64_t *targets,
    uint8_t *kinds
) {
    int64_t next = address + res->length;
    if (pointer_size == 4) {
        next &= UINT32_MAX;
    }
    uint32_t mask = res->opcode_mask;

    if (res->type_class == TYPE_RET) {
        return 0;
    }

    if (res->type_class == TYPE_BRANCH) {
        if (mask & OPCODE_BRANCHIND) {
            kinds[0] = KIND_UNK_LOCAL;
            return 1;
        }
        if (!(mask & OPCODE_BRANCH) && !(mask & OPCODE_CBRANCH)) {
            kinds[0] = KIND_UNK_LOCAL;
            return 1;
        }
        int64_t target;
        if (!relative_target(res, win, available, address, pointer_size, &target)) {
            kinds[0] = KIND_UNK_LOCAL;
            return 1;
        }
        if (mask & OPCODE_CBRANCH) {
            targets[0] = target;
            kinds[0] = KIND_ABSOLUTE;
            if (target == next) {
                return 1;
            }
            targets[1] = next;
            kinds[1] = KIND_ABSOLUTE;
            return 2;
        }
        targets[0] = target;
        kinds[0] = KIND_ABSOLUTE;
        return 1;
    }

    if (res->type_class == TYPE_CALL) {
        int64_t target;
        if (mask & OPCODE_CALLIND) {
            kinds[0] = KIND_UNK_NONLOCAL;
        } else if (relative_target(res, win, available, address, pointer_size, &target)) {
            targets[0] = target;
            kinds[0] = KIND_ABSOLUTE;
        } else {
            kinds[0] = KIND_UNK_NONLOCAL;
        }
        if (kinds[0] == KIND_ABSOLUTE && targets[0] == next) {
            return 1;
        }
        targets[1] = next;
        kinds[1] = KIND_ABSOLUTE;
        return 2;
    }

    targets[0] = next;
    kinds[0] = KIND_ABSOLUTE;
    return 1;
}

// ------------------------------------------------------------ address space

__device__ __forceinline__ int segment_of(const Env *env, int64_t address) {
    if (env->ordered_segments && env->nsegs > 8) {
        int low = 0, high = env->nsegs;
        while (low < high) {
            int middle = low + ((high - low) >> 1);
            if (env->segs[middle].va <= address) {
                low = middle + 1;
            } else {
                high = middle;
            }
        }
        return low > 0 && address < env->segs[low - 1].va + env->segs[low - 1].mem_size ? low - 1 : -1;
    }
    for (int i = 0; i < env->nsegs; ++i) {
        const Seg *seg = &env->segs[i];
        if (address >= seg->va && address < seg->va + seg->mem_size) {
            return i;
        }
    }
    return -1;
}

__device__ __forceinline__ uint8_t segment_byte(const Env *env, const Seg *seg, int64_t offset) {
    if (offset >= seg->file_size) {
        return 0;
    }
    int64_t position = seg->file_offset + offset;
    if (position < 0 || position >= env->image_len) {
        return 0;
    }
    return env->image[position];
}

__device__ __forceinline__ uint8_t fetch_byte(const Env *env, int64_t address) {
    int index = segment_of(env, address);
    if (index < 0) {
        return 0;
    }
    const Seg *seg = &env->segs[index];
    return segment_byte(env, seg, address - seg->va);
}

__device__ __forceinline__ bool read_bytes(
    const Env *env, int64_t address, int length, uint8_t *buffer
) {
    for (int i = 0; i < length;) {
        int index = segment_of(env, address + i);
        if (index < 0) {
            return false;
        }
        const Seg *seg = &env->segs[index];
        int64_t offset = address + i - seg->va;
        // Overlapping segments retain the per-byte mapping precedence.
        int64_t span = env->ordered_segments ? seg->mem_size - offset : 1;
        int chunk = span < length - i ? (int)span : length - i;
        for (int byte = 0; byte < chunk; ++byte) {
            buffer[i + byte] = segment_byte(env, seg, offset + byte);
        }
        i += chunk;
    }
    return true;
}

__device__ __forceinline__ int contiguous_span(
    const Env *env, int64_t address, int limit
) {
    int span = 0;
    for (int pass = 0; pass <= env->nsegs && span < limit; ++pass) {
        int64_t current = address + span;
        int index = segment_of(env, current);
        if (index < 0) {
            break;
        }
        int64_t end = env->segs[index].va + env->segs[index].mem_size;
        int64_t add = end - current;
        if (add > limit - span) {
            add = limit - span;
        }
        span += (int)add;
    }
    return span;
}

__device__ __forceinline__ int find_entry(
    const uint64_t *entries, int count, uint64_t value
) {
    if (count == 0 || value < entries[0] || value > entries[count - 1]) {
        return -1;
    }
    int low = 0;
    int high = count - 1;
    while (low <= high) {
        int middle = low + ((high - low) >> 1);
        uint64_t candidate = entries[middle];
        if (candidate == value) {
            return middle;
        }
        if (candidate < value) {
            low = middle + 1;
        } else {
            high = middle - 1;
        }
    }
    return -1;
}

// ------------------------------------------------------------------- kernels

__global__ void check_addresses_kernel(
    const Env env, int64_t start, int count, uint8_t *avail
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) {
        return;
    }
    avail[i] = (uint8_t)contiguous_span(
        &env, start + i, MAX_INSTRUCTION_LENGTH);
}

__global__ void decode_range_kernel(
    const Env env,
    int64_t start,
    int count,
    const uint8_t *avail,
    int root,
    uint64_t context,
    int pointer_size,
    uint8_t *out_status,
    uint8_t *out_type,
    uint16_t *out_length,
    int64_t *out_targets,
    uint8_t *out_kinds
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) {
        return;
    }
    int64_t address = start + i;
    int available = avail[i];
    if (available <= 0) {
        out_status[i] = STATUS_UNDECODED;
        out_type[i] = 0;
        out_length[i] = 0;
        out_kinds[i * 2] = KIND_NONE;
        out_kinds[i * 2 + 1] = KIND_NONE;
        return;
    }

    uint8_t window[MAX_INSTRUCTION_LENGTH];
    for (int k = 0; k < MAX_INSTRUCTION_LENGTH; ++k) {
        window[k] = (k < available) ? fetch_byte(&env, address + k) : 0;
    }

    Env local = env;
    local.win = window;
    Resolution res;
    int status = resolve_full(&local, root, context, &res);
    if (status == 2) {
        out_status[i] = STATUS_DEFER;
        out_type[i] = 0;
        out_length[i] = 0;
        out_kinds[i * 2] = KIND_NONE;
        out_kinds[i * 2 + 1] = KIND_NONE;
        return;
    }
    if (status != 0 || res.length <= 0 || res.length > available) {
        out_status[i] = STATUS_UNDECODED;
        out_type[i] = 0;
        out_length[i] = 0;
        out_kinds[i * 2] = KIND_NONE;
        out_kinds[i * 2 + 1] = KIND_NONE;
        return;
    }

    int64_t targets[2] = {0, 0};
    uint8_t kinds[2] = {KIND_NONE, KIND_NONE};
    build_flows(&res, window, available, address, pointer_size, targets, kinds);

    if (res.type_class == TYPE_NONE) {
        out_status[i] = STATUS_DEFER;
        out_type[i] = 0;
    } else if (res.type_class == TYPE_ARITHMETIC ||
               res.type_class == TYPE_NOP) {
        out_status[i] = STATUS_STRAIGHT;
        out_type[i] = (uint8_t)res.type_class;
    } else {
        out_status[i] = STATUS_FLOW;
        out_type[i] = (uint8_t)res.type_class;
    }
    out_length[i] = (uint16_t)res.length;
    out_targets[i * 2] = targets[0];
    out_targets[i * 2 + 1] = targets[1];
    out_kinds[i * 2] = kinds[0];
    out_kinds[i * 2 + 1] = kinds[1];
}

__device__ void record_hit(
    uint64_t *hits, int *counter, uint64_t address, uint64_t value
) {
    int slot = atomicAdd(counter, 1);
    hits[slot * 2] = address;
    hits[slot * 2 + 1] = value;
}

__device__ uint32_t little_endian_word(const uint8_t *buffer) {
    return (uint32_t)buffer[0] | (uint32_t)buffer[1] << 8 |
           (uint32_t)buffer[2] << 16 | (uint32_t)buffer[3] << 24;
}

__device__ unsigned riscv_state_id(uint32_t word, unsigned field) {
    unsigned bits = (field >> 5) & 7;
    return (field >> 8) + ((word >> (field & 31)) & ((1u << bits) - 1));
}

__device__ bool riscv_direct_target(
    uint32_t word, int length, uint64_t address, uint64_t mask, uint64_t *target
);

enum RiscvStateKind {
    RISCV_CONDITIONAL_BRANCH = 4,
    RISCV_DIRECT_JUMP = 5,
    RISCV_DIRECT_CALL = 6,
    RISCV_RETURN = 7,
    RISCV_INDIRECT_CALL = 8,
};

__global__ void riscv_states_kernel(
    const Env env, int64_t start, int size, int root, uint64_t context,
    int recipes, int xlen, uint32_t *out
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= size / 2) {
        return;
    }
    out[i] = 0;
    int offset = i * 2;
    int64_t address = start + offset;
    uint8_t window[MAX_INSTRUCTION_LENGTH] = {};
    if ((xlen == 32 && (uint64_t)address > UINT32_MAX) ||
        !read_bytes(&env, address, 2, window) || (window[0] & 0x1f) == 0x1f) {
        return;
    }
    int length = (window[0] & 3) == 3 ? 4 : 2;
    if (length == 4 && (offset + 4 > size ||
                        (xlen == 32 && (uint64_t)address + 2 > UINT32_MAX) ||
                        !read_bytes(&env, address + 2, 2, window + 2))) {
        return;
    }
    uint32_t word = little_endian_word(window);
    // Match the scalar decoder's extra reserved compressed forms.
    if (length == 2 && ((word >> 7) & 31) == 0 &&
        ((word & 0xe003) == 0x4002 ||
         (xlen == 64 && ((word & 0xe003) == 0x6002 || (word & 0xe003) == 0x2001)))) {
        return;
    }

    Env local = env;
    local.win = window;
    Resolution resolved;
    if (resolve_full(&local, root, context, &resolved, recipes) != 0 || resolved.length != length) {
        return;
    }
    const int32_t *recipe = env.tables + recipes + resolved.constructor * 4;
    unsigned write = riscv_state_id(word, recipe[1]);
    unsigned first = riscv_state_id(word, recipe[2]);
    unsigned second = riscv_state_id(word, recipe[3]);
    if (first == second) {
        second = 0;
    }
    unsigned kind = recipe[0];
    if (kind == RISCV_RETURN) {
        if ((length == 2 && (word == 0x8082 || word == 0x8282)) ||
            (length == 4 && (word == 0x00008067 || word == 0x00028067))) {
            out[i] = length | kind << 3 | write << 6;
        }
    } else if (kind == RISCV_INDIRECT_CALL) {
        if (write == 1 || write == 5) {
            unsigned displacement = length == 4 ? word >> 20 : 0;
            out[i] = length | RISCV_DIRECT_CALL << 3 | 1u << 6 | (write == 5) << 7 |
                     first << 8 | displacement << 13;
        }
    } else if (kind == RISCV_CONDITIONAL_BRANCH || kind == RISCV_DIRECT_JUMP || kind == RISCV_DIRECT_CALL) {
        if (kind == RISCV_DIRECT_CALL && write != 1 && write != 5) {
            return;
        }
        uint64_t displacement;
        uint64_t mask = xlen == 32 ? UINT32_MAX : UINT64_MAX;
        if (!riscv_direct_target(word, length, 0, mask, &displacement)) {
            return;
        }
        // Conditional branches pack two source states and a signed 13-bit
        // displacement. Jumps and calls use 21 bits, and calls encode the
        // link register to select the ABI effects on the host.
        if (kind == RISCV_CONDITIONAL_BRANCH) {
            out[i] = length | kind << 3 | first << 6 | second << 12 | (displacement & 0x1fff) << 18;
        } else if (kind == RISCV_DIRECT_CALL) {
            out[i] = length | kind << 3 | (write == 5) << 7 | (displacement & 0x1fffff) << 8;
        } else {
            out[i] = length | kind << 3 | (displacement & 0x1fffff) << 6;
        }
    } else {
        out[i] = length | kind << 3 | write << 6 | first << 12 | second << 18;
    }
}

__global__ void scan_pointers_kernel(
    const Env env,
    int64_t start,
    int count,
    const uint64_t *entries,
    int nentries,
    int pointer_size,
    uint64_t *hits,
    int *counter
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) {
        return;
    }
    int64_t address = start + i;
    uint8_t buffer[4];
    if (!read_bytes(&env, address, 4, buffer)) {
        return;
    }
    uint32_t low = little_endian_word(buffer);
    if (find_entry(entries, nentries, low) >= 0) {
        record_hit(hits, counter, address, low);
    }
    if (pointer_size == 8 && read_bytes(&env, address + 4, 4, buffer)) {
        uint32_t high = little_endian_word(buffer);
        // A zero high word would duplicate the 32-bit hit.
        uint64_t wide = (uint64_t)high << 32 | low;
        if (high && find_entry(entries, nentries, wide) >= 0) {
            record_hit(hits, counter, address, wide);
        }
    }
}

__device__ int32_t sign_extend(uint32_t value, unsigned bits) {
    uint32_t sign = 1u << (bits - 1);
    return (int32_t)(value ^ sign) - (int32_t)sign;
}

// Match the split immediates in isa/riscv/encoding.py. The reference scan
// validates surviving candidates with SLEIGH on the host.
__device__ bool riscv_direct_target(
    uint32_t word, int length, uint64_t address, uint64_t mask, uint64_t *target
) {
    int32_t offset;
    if (length == 4) {
        switch (word & 0x7f) {
        case 0x63:  // B-type branches
            offset = sign_extend(((word >> 7) & 0x1e) | ((word >> 20) & 0x7e0) |
                                  ((word << 4) & 0x800) | ((word >> 19) & 0x1000), 13);
            break;
        case 0x6f:  // JAL
            offset = sign_extend(((word >> 20) & 0x7fe) | ((word >> 9) & 0x800) |
                                  (word & 0xff000) | ((word >> 11) & 0x100000), 21);
            break;
        case 0x67:  // JALR with the zero register as the base
            if ((word >> 15) & 31) {
                return false;
            }
            *target = (uint64_t)sign_extend(word >> 20, 12) & mask & ~1ull;
            return true;
        default:
            return false;
        }
    } else {
        if ((word & 3) != 1) {
            return false;
        }
        unsigned funct3 = word >> 13;
        if (funct3 >= 6) {  // C.BEQZ / C.BNEZ
            offset = sign_extend(((word >> 2) & 0x6) | ((word >> 7) & 0x18) |
                                  ((word << 3) & 0x20) | ((word << 1) & 0xc0) |
                                  ((word >> 4) & 0x100), 9);
        } else if (funct3 == 5 || (funct3 == 1 && mask == UINT32_MAX)) {  // C.J / RV32 C.JAL
            offset = sign_extend(((word >> 2) & 0xe) | ((word >> 7) & 0x10) |
                                  ((word << 3) & 0x20) | ((word >> 1) & 0x40) |
                                  ((word << 1) & 0x80) | ((word >> 1) & 0x300) |
                                  ((word << 2) & 0x400) | ((word >> 1) & 0x800), 12);
        } else {
            return false;
        }
    }
    *target = (address + offset) & mask;
    return true;
}

__global__ void scan_riscv_flow_kernel(
    const Env env, int64_t start, int count,
    const uint64_t *entries, int nentries, uint64_t mask, uint64_t *hits, int *counter
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int offset = i * 2 + (start & 1);
    if (offset >= count) {
        return;
    }
    int64_t address = start + offset;
    uint8_t buffer[4] = {};
    if ((uint64_t)address > mask || !read_bytes(&env, address, 2, buffer) ||
        (buffer[0] & 0x1f) == 0x1f) {
        return;
    }
    int length = (buffer[0] & 3) == 3 ? 4 : 2;
    if (length == 4 && ((uint64_t)address + 2 > mask ||
                        !read_bytes(&env, address + 2, 2, buffer + 2))) {
        return;
    }
    uint32_t word = little_endian_word(buffer);
    uint64_t target;
    // Conditional branches report fallthrough. Some other decoded flows can
    // also report a reference when their fallthrough wraps at XLEN.
    if (find_entry(entries, nentries, (address + length) & mask) >= 0 ||
        (riscv_direct_target(word, length, address, mask, &target) &&
         find_entry(entries, nentries, target) >= 0)) {
        record_hit(hits, counter, address, word);
    }
}

enum ThumbFlowKind {
    THUMB_DEFER, THUMB_ARITHMETIC, THUMB_NOP, THUMB_BRANCH, THUMB_CONDITIONAL, THUMB_CALL,
};

struct ThumbFlow {
    uint32_t word;
    uint32_t info;  // Width in the low byte, ThumbFlowKind in the next byte.
    uint32_t target;
};

__device__ ThumbFlow thumb_flow(const Env &env, int64_t address) {
    uint8_t bytes[4] = {};
    if ((uint64_t)address >= UINT32_MAX || !read_bytes(&env, address, 2, bytes)) {
        return {};
    }
    unsigned first = bytes[0] | bytes[1] << 8;
    unsigned length = first >= 0xe800 ? 4 : 2;
    if (length == 4 && ((uint64_t)address > UINT32_MAX - 3 ||
                        !read_bytes(&env, address + 2, 2, bytes + 2))) {
        return {};
    }
    unsigned second = bytes[2] | bytes[3] << 8;
    ThumbFlowKind kind = THUMB_DEFER;
    int32_t offset = 0;
    if (length == 2) {
        if (first == 0x46ff) {
            kind = THUMB_BRANCH;  // MOV PC,PC reads PC + 4.
        } else if ((first & 0xf800) == 0xe000) {
            kind = THUMB_BRANCH;
            offset = sign_extend((first & 0x7ff) << 1, 12);
        } else if ((first & 0xf000) == 0xd000 && (first & 0xf00) < 0xe00) {
            kind = THUMB_CONDITIONAL;
            offset = sign_extend((first & 0xff) << 1, 9);
        } else if ((first & 0xf500) == 0xb100) {
            kind = THUMB_CONDITIONAL;
            offset = ((first >> 3) & 0x40) | ((first >> 2) & 0x3e);
        } else if (first >= 0x2000 && first < 0x4000) {
            kind = THUMB_ARITHMETIC;  // MOV/CMP/ADD/SUB imm8, all low registers.
        } else if (first == 0xbf00) {
            kind = THUMB_NOP;
        }
    } else if ((first & 0xf800) == 0xf000) {
        unsigned opcode = second & 0xd000;
        if (opcode == 0x9000 || opcode == 0xd000) {
            kind = opcode == 0xd000 ? THUMB_CALL : THUMB_BRANCH;
            unsigned s = (first >> 10) & 1;
            unsigned i1 = 1 ^ ((second >> 13) & 1) ^ s;
            unsigned i2 = 1 ^ ((second >> 11) & 1) ^ s;
            offset = sign_extend((s << 24) | (i1 << 23) | (i2 << 22) |
                                 ((first & 0x3ff) << 12) | ((second & 0x7ff) << 1), 25);
        } else if (opcode == 0x8000 && (first & 0x3c0) < 0x380) {
            kind = THUMB_CONDITIONAL;
            offset = sign_extend(((first & 0x400) << 10) | ((second & 0x800) << 8) |
                                 ((second & 0x2000) << 5) | ((first & 0x3f) << 12) |
                                 ((second & 0x7ff) << 1), 21);
        }
    }
    return {first | second << 16, length | (unsigned)kind << 8, (uint32_t)(address + 4 + offset)};
}

__global__ void decode_thumb_kernel(const Env env, int64_t start, int parcels, ThumbFlow *out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < parcels) {
        out[i] = thumb_flow(env, start + i * 2);
    }
}

__global__ void scan_thumb_flow_kernel(
    const Env env, int64_t start, int count,
    const uint64_t *entries, int nentries, uint64_t *hits, int *counter
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int offset = i * 2 + (start & 1);
    if (offset >= count) {
        return;
    }
    int64_t address = start + offset;
    ThumbFlow flow = thumb_flow(env, address);
    unsigned kind = flow.info >> 8;
    unsigned length = flow.info & 0xff;
    if (length && ((kind >= THUMB_BRANCH && find_entry(entries, nentries, flow.target) >= 0) ||
                   (kind == THUMB_CONDITIONAL &&
                    find_entry(entries, nentries, (uint32_t)(address + length)) >= 0) ||
                   (address + length > UINT32_MAX &&
                    find_entry(entries, nentries, (uint32_t)(address + length)) >= 0))) {
        record_hit(hits, counter, address, flow.word);
    }
}

enum A64Kind {
    A64_UNMAPPED, A64_DEFER, A64_ARITHMETIC, A64_NOP, A64_BRANCH, A64_CONDITIONAL, A64_CALL,
};

struct A64Flow {
    uint32_t word;
    uint32_t kind;
    uint64_t target;
};

__device__ A64Flow a64_flow(const Env &env, int64_t address) {
    uint8_t bytes[4];
    if (!read_bytes(&env, address, 4, bytes)) {
        return {};
    }
    uint32_t word = little_endian_word(bytes);
    A64Kind kind = A64_DEFER;
    int32_t displacement = 0;
    // Match the A64 immediate fields and B.cond condition handling in isa/aarch64.
    if ((word & 0x7c000000) == 0x14000000) {
        kind = word & 0x80000000 ? A64_CALL : A64_BRANCH;
        displacement = sign_extend(word & 0x03ffffff, 26) * 4;
    } else if ((word & 0xff000000) == 0x54000000 || (word & 0x7e000000) == 0x34000000) {
        kind = word >> 24 == 0x54 && (word & 14) == 14 ? A64_BRANCH : A64_CONDITIONAL;
        displacement = sign_extend((word >> 5) & 0x7ffff, 19) * 4;
    } else if ((word & 0x7e000000) == 0x36000000) {
        kind = A64_CONDITIONAL;
        displacement = sign_extend((word >> 5) & 0x3fff, 14) * 4;
    } else if (word == 0xd503201f) {
        kind = A64_NOP;
    } else if ((word & 0x1f800000) == 0x11000000) {
        kind = A64_ARITHMETIC;  // ADD/SUB immediate, with or without flags.
    }
    return {word, kind, (uint64_t)address + displacement};
}

// A32 uses the same packed rows as A64. Defer non-branches to Capstone.
__device__ A64Flow a32_flow(const Env &env, int64_t address) {
    uint8_t bytes[4];
    if (!read_bytes(&env, address, 4, bytes)) {
        return {};
    }
    uint32_t word = little_endian_word(bytes);
    if ((word >> 28) == 15 || (word & 0x0e000000) != 0x0a000000) {
        return {word, A64_DEFER, 0};
    }
    A64Kind kind = word & 0x01000000 ? A64_CALL : (word >> 28) < 14 ? A64_CONDITIONAL : A64_BRANCH;
    uint32_t target = (uint32_t)address + 8 + sign_extend(word & 0xffffff, 24) * 4;
    return {word, kind, target};
}

__global__ void decode_arm_kernel(const Env env, int64_t start, int count, A64Flow *out, bool a32) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        int64_t address = start + (int64_t)i * 4;
        out[i] = a32 ? a32_flow(env, address) : a64_flow(env, address);
    }
}

__global__ void scan_a64_flow_kernel(
    const Env env, int64_t start, int count,
    const uint64_t *entries, int nentries, uint64_t *hits, int *counter
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int64_t offset = (int64_t)i * 4 + (-(uint64_t)start & 3);
    if (offset >= count) {
        return;
    }
    int64_t address = start + offset;
    A64Flow flow = a64_flow(env, address);
    if ((flow.kind >= A64_BRANCH && find_entry(entries, nentries, flow.target) >= 0) ||
        (flow.kind == A64_CONDITIONAL && find_entry(entries, nentries, address + 4) >= 0)) {
        record_hit(hits, counter, address, flow.word);
    }
}

// The row table starts with offsets, followed by sorted encoding IDs. Each
// encoding ID carries the instruction length in its low byte.
__global__ void outline_intersections_kernel(
    const uint32_t *rows, int row_count, const uint32_t *anchors, int call_length,
    uint64_t *hits, int *counter
) {
    int other = blockIdx.x * blockDim.x + threadIdx.x;
    if (other >= row_count) {
        return;
    }
    uint32_t anchor = anchors[blockIdx.y];
    uint32_t begin = rows[anchor];
    uint32_t end = rows[anchor + 1];
    uint32_t right = rows[other];
    uint32_t right_end = rows[other + 1];
    unsigned shared_bytes = 0;
    uint64_t mask = 0;
    for (uint32_t left = begin; left < end && right < right_end; ++left) {
        uint32_t encoding = rows[left];
        while (right < right_end && rows[right] < encoding) {
            ++right;
        }
        if (right < right_end && rows[right] == encoding) {
            mask |= 1ull << (left - begin);
            shared_bytes += encoding & 0xff;
            ++right;
        }
    }
    if (shared_bytes > (unsigned)call_length) {
        uint64_t pair = (uint64_t)anchor << 32 | (uint32_t)other;
        record_hit(hits, counter, pair, mask);
    }
}

__global__ void outline_conflicts_kernel(const uint64_t *rows, int count, uint64_t *out) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= count) {
        return;
    }
    const uint64_t *instruction = rows + index * 4;
    int position = (int)instruction[0];
    const uint64_t *block = instruction - position * 4;
    uint64_t mask = 0;
    for (int earlier = 0; earlier < position; ++earlier) {
        const uint64_t *gap = block + earlier * 4;
        if (instruction[1] || gap[1] ||
            (gap[3] & (instruction[2] | instruction[3])) || (gap[2] & instruction[3])) {
            mask |= 1ull << earlier;
        }
    }
    out[index] = mask;
}

// Row layout and stack operations are shared with isa/x86_64/isa.py.
enum StackOp { KEEP, ADJUST, PUSH, POP, POP_FRAME, LEAVE, SET_FRAME,
               RESTORE_STACK, CLEAR_FRAME, UNKNOWN };
enum StackFlags { READS = 1, WRITES = 2, UNTRACKED = 4, DEFER = 8, RETURN = 16,
                  CALL = 32, HAS_SUCCESSORS = 64, FAR_RETURN = 128 };
enum StackVerdict : uint8_t { SLOT_LIVE, SLOT_DEAD, SLOT_CPU };

struct StackPosition {
    int pc;
    int64_t rsp;
    int64_t rbp;
};

__device__ bool slot_overlaps(int64_t start, int64_t end, int64_t site_rsp, int pointer_size) {
    return start < site_rsp && site_rsp - pointer_size < end;
}

__device__ StackVerdict check_stack_slot(const int32_t *rows, const int32_t *orders,
                                         const int32_t *site, int pointer_size) {
    rows += (size_t)site[0] * 8;
    int block_start = site[1], block_end = site[2];
    int window_start = site[3], window_end = site[4], order = site[5];
    int64_t site_rsp = site[6];
    const int64_t unknown_rbp = INT64_MIN;

    // Only block entries and the initial suffix enter the worklist. A path
    // through the reordered window again stops at its call.
    StackPosition pending[16];
    StackPosition visited[32];
    int pending_count = 1, visited_count = 0, steps = 0;
    pending[0] = {window_end, site_rsp, site[7] == INT32_MIN ? unknown_rbp : site[7]};

    while (pending_count) {
        StackPosition state = pending[--pending_count];
        bool seen = false;
        for (int i = 0; i < visited_count; ++i) {
            const StackPosition &prior = visited[i];
            if (prior.pc == state.pc && prior.rsp == state.rsp && prior.rbp == state.rbp) {
                seen = true;
                break;
            }
        }
        if (seen) {
            continue;
        }
        if (visited_count == 32) {
            return SLOT_CPU;
        }
        visited[visited_count++] = state;

        for (int pc = state.pc; ; ++pc) {
            if (++steps > 256) {
                return SLOT_CPU;
            }
            if (pc == window_start) {
                if (state.rsp != site_rsp) {
                    return SLOT_LIVE;
                }
                break;
            }

            int index = pc;
            if (order >= 0 && pc >= block_start && pc < block_end) {
                index = orders[(size_t)order + pc - block_start];
            }
            const int32_t *row = rows + (size_t)index * 8;
            int op = row[0], amount = row[1], base = row[2], flags = row[5];
            if (flags & DEFER) {
                return SLOT_CPU;
            }
            if (flags & UNTRACKED) {
                return SLOT_LIVE;
            }
            if (base) {
                int64_t origin = base == 1 ? state.rsp : state.rbp;
                if (origin == unknown_rbp) {
                    return SLOT_LIVE;
                }
                int64_t start = origin + row[3];
                int64_t end = start + row[4];
                if (slot_overlaps(start, end, site_rsp, pointer_size)) {
                    if ((flags & READS) || !(flags & WRITES)) {
                        return SLOT_LIVE;
                    }
                    if (start <= site_rsp - pointer_size && end >= site_rsp) {
                        break;
                    }
                }
            }
            if (flags & RETURN) {
                if ((flags & FAR_RETURN) || slot_overlaps(state.rsp, state.rsp + pointer_size, site_rsp, pointer_size)) {
                    return SLOT_LIVE;
                }
                break;
            }
            if (flags & CALL) {
                if (state.rsp != site_rsp) {
                    return SLOT_LIVE;
                }
                break;
            }
            if (op == PUSH && state.rsp == site_rsp) {
                break;
            }
            if ((op == POP || op == POP_FRAME) &&
                slot_overlaps(state.rsp, state.rsp + pointer_size, site_rsp, pointer_size)) {
                return SLOT_LIVE;
            }
            if (op == LEAVE && (state.rbp == unknown_rbp ||
                slot_overlaps(state.rbp, state.rbp + pointer_size, site_rsp, pointer_size))) {
                return SLOT_LIVE;
            }
            switch (op) {
                case KEEP: break;
                case ADJUST:
                case PUSH:
                case POP: state.rsp += amount; break;
                case POP_FRAME: state.rsp += amount; state.rbp = unknown_rbp; break;
                case LEAVE: state.rsp = state.rbp + amount; state.rbp = unknown_rbp; break;
                case SET_FRAME: state.rbp = state.rsp; break;
                case RESTORE_STACK:
                    if (state.rbp == unknown_rbp) {
                        return SLOT_LIVE;
                    }
                    state.rsp = state.rbp;
                    break;
                case CLEAR_FRAME: state.rbp = unknown_rbp; break;
                default: return SLOT_LIVE;
            }
            if (flags & HAS_SUCCESSORS) {
                if (row[6] < 0) {
                    return SLOT_LIVE;
                }
                int count = row[7] < 0 ? 1 : 2;
                if (pending_count + count > 16) {
                    return SLOT_CPU;
                }
                if (count == 2) {
                    pending[pending_count++] = {row[7], state.rsp, state.rbp};
                }
                pending[pending_count++] = {row[6], state.rsp, state.rbp};
                break;
            }
        }
    }
    return SLOT_DEAD;
}

__global__ void outline_stack_slots_kernel(const int32_t *rows, const int32_t *orders,
                                            const int32_t *sites, int count, int pointer_size, uint8_t *out) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < count) {
        out[index] = check_stack_slot(rows, orders, sites + (size_t)index * 8, pointer_size);
    }
}

// One CUDA block owns a function. Rows contain its transfer, open-exit
// flag, and up to two function-local successor indices.
constexpr int LINK_MAX_BLOCKS = 1024;
constexpr int LINK_MAX_ROUNDS = 64;

__device__ bool link_live_after(const int32_t *row, const uint8_t *entries) {
    return row[1] || (row[2] >= 0 && entries[row[2]]) || (row[3] >= 0 && entries[row[3]]);
}

__global__ void riscv_link_liveness_kernel(
    const int32_t *rows, const int32_t *offsets, uint8_t *result
) {
    int start = offsets[blockIdx.x];
    int count = offsets[blockIdx.x + 1] - start;
    rows += (size_t)start * 4;
    result += start;
    if (count > LINK_MAX_BLOCKS) {
        for (int i = threadIdx.x; i < count; i += blockDim.x) {
            result[i] = 2;
        }
        return;
    }

    __shared__ uint8_t entries[2][LINK_MAX_BLOCKS];
    for (int i = threadIdx.x; i < count; i += blockDim.x) {
        entries[0][i] = 0;
    }
    __syncthreads();

    // Liveness is monotone, starting with the least solution (all dead).
    // Publish exits only after every entry reaches the fixed point.
    int current = 0;
    for (int round = 0; round < LINK_MAX_ROUNDS; ++round) {
        bool changed = false;
        for (int i = threadIdx.x; i < count; i += blockDim.x) {
            const int32_t *row = rows + (size_t)i * 4;
            bool live = row[0] == 1 || (row[0] == 0 && link_live_after(row, entries[current]));
            entries[1 - current][i] = live;
            changed |= live != entries[current][i];
        }
        if (!__syncthreads_or(changed)) {
            for (int i = threadIdx.x; i < count; i += blockDim.x) {
                result[i] = link_live_after(rows + (size_t)i * 4, entries[current]);
            }
            return;
        }
        current = 1 - current;
    }
    for (int i = threadIdx.x; i < count; i += blockDim.x) {
        result[i] = 2;
    }
}

// ------------------------------------------------------------------- host API

struct Handle {
    int32_t *tables;
    uint64_t *entries;
    int nentries;
    uint8_t *image;
    Seg *segs;
    int nsegs;
    int64_t image_len;
    uint64_t *scan_scratch;
    size_t scan_bytes;
    uint64_t *reference_hits;
    size_t reference_bytes;
    bool ordered_segments;
};

static Env make_env(const Handle *handle);

static cudaError_t reserve_scan_buffer(Handle *handle, size_t bytes) {
    if (bytes <= handle->scan_bytes) {
        return cudaSuccess;
    }
    uint64_t *device = nullptr;
    cudaError_t error = cudaMalloc((void **)&device, bytes);
    if (error == cudaSuccess) {
        cudaFree(handle->scan_scratch);
        handle->scan_scratch = device;
        handle->scan_bytes = bytes;
    }
    return error;
}

static void launch_1d(int count, int *blocks, int *threads) {
    *threads = 256;
    *blocks = (count + *threads - 1) / *threads;
}

extern "C" int codezip_riscv_link_liveness(
    const int32_t *rows, int count, const int32_t *offsets, int functions, uint8_t *out
) {
    size_t row_bytes = (size_t)count * 4 * sizeof(int32_t);
    size_t offset_bytes = ((size_t)functions + 1) * sizeof(int32_t);
    int32_t *device = nullptr;
    cudaError_t error = cudaMalloc((void **)&device, row_bytes + offset_bytes + count);
    if (error != cudaSuccess) {
        return (int)error;
    }
    int32_t *d_offsets = device + (size_t)count * 4;
    uint8_t *d_out = (uint8_t *)(d_offsets + functions + 1);
    error = cudaMemcpy(device, rows, row_bytes, cudaMemcpyHostToDevice);
    if (error == cudaSuccess) {
        error = cudaMemcpy(d_offsets, offsets, offset_bytes, cudaMemcpyHostToDevice);
    }
    if (error == cudaSuccess) {
        riscv_link_liveness_kernel<<<functions, 128>>>(device, d_offsets, d_out);
        error = cudaGetLastError();
    }
    if (error == cudaSuccess) {
        error = cudaMemcpy(out, d_out, count, cudaMemcpyDeviceToHost);
    }
    cudaFree(device);
    return (int)error;
}

extern "C" int codezip_outline_stack_slots(
    const int32_t *rows, int row_words, const int32_t *orders, int order_words,
    const int32_t *sites, int count, int pointer_size, uint8_t *out
) {
    size_t row_bytes = (size_t)row_words * sizeof(int32_t);
    size_t order_bytes = (size_t)order_words * sizeof(int32_t);
    size_t site_bytes = (size_t)count * 8 * sizeof(int32_t);
    int32_t *device = nullptr;
    cudaError_t error = cudaMalloc((void **)&device, row_bytes + order_bytes + site_bytes + count);
    if (error != cudaSuccess) {
        return (int)error;
    }
    int32_t *d_orders = device + row_words;
    int32_t *d_sites = d_orders + order_words;
    uint8_t *d_out = (uint8_t *)(d_sites + (size_t)count * 8);
    error = cudaMemcpy(device, rows, row_bytes, cudaMemcpyHostToDevice);
    if (error == cudaSuccess && order_words) {
        error = cudaMemcpy(d_orders, orders, order_bytes, cudaMemcpyHostToDevice);
    }
    if (error == cudaSuccess) {
        error = cudaMemcpy(d_sites, sites, site_bytes, cudaMemcpyHostToDevice);
    }
    if (error == cudaSuccess) {
        int blocks, threads;
        launch_1d(count, &blocks, &threads);
        outline_stack_slots_kernel<<<blocks, threads>>>(device, d_orders, d_sites, count, pointer_size, d_out);
        error = cudaGetLastError();
    }
    if (error == cudaSuccess) {
        error = cudaMemcpy(out, d_out, count, cudaMemcpyDeviceToHost);
    }
    cudaFree(device);
    return (int)error;
}

extern "C" int codezip_outline_conflicts(const uint64_t *rows, int count, uint64_t *out) {
    uint64_t *d_rows = nullptr;
    uint64_t *d_out = nullptr;
    size_t out_bytes = (size_t)count * sizeof(uint64_t);
    size_t row_bytes = out_bytes * 4;
    cudaError_t error = cudaMalloc((void **)&d_rows, row_bytes);
    if (error == cudaSuccess) {
        error = cudaMemcpy(d_rows, rows, row_bytes, cudaMemcpyHostToDevice);
    }
    if (error == cudaSuccess) {
        error = cudaMalloc((void **)&d_out, out_bytes);
    }
    if (error == cudaSuccess) {
        int blocks, threads;
        launch_1d(count, &blocks, &threads);
        outline_conflicts_kernel<<<blocks, threads>>>(d_rows, count, d_out);
        error = cudaGetLastError();
    }
    if (error == cudaSuccess) {
        error = cudaMemcpy(out, d_out, out_bytes, cudaMemcpyDeviceToHost);
    }
    cudaFree(d_out);
    cudaFree(d_rows);
    return (int)error;
}

extern "C" int codezip_riscv_states(
    void *opaque, int64_t start, int size, int root, uint64_t context,
    int recipes, int xlen, uint32_t *out
) {
    Handle *handle = (Handle *)opaque;
    if (handle == nullptr || handle->tables == nullptr || start % 2 || size < 2) {
        return (int)cudaErrorInvalidValue;
    }
    size_t bytes = (size_t)(size / 2) * sizeof(uint32_t);
    cudaError_t error = reserve_scan_buffer(handle, bytes);
    uint32_t *device = (uint32_t *)handle->scan_scratch;
    if (error == cudaSuccess) {
        int blocks, threads;
        launch_1d(size / 2, &blocks, &threads);
        riscv_states_kernel<<<blocks, threads>>>(
            make_env(handle), start, size, root, context, recipes, xlen, device);
        error = cudaGetLastError();
    }
    if (error == cudaSuccess) {
        error = cudaMemcpy(out, device, bytes, cudaMemcpyDeviceToHost);
    }
    return (int)error;
}

struct OutlineMatcher {
    uint32_t *rows;
    uint32_t *anchors;
    uint64_t *hits;
    int *counter;
    int row_count;
    int max_anchors;
};

extern "C" void codezip_close_outline_matcher(void *opaque) {
    OutlineMatcher *matcher = (OutlineMatcher *)opaque;
    if (matcher != nullptr) {
        cudaFree(matcher->counter);
        cudaFree(matcher->hits);
        cudaFree(matcher->anchors);
        cudaFree(matcher->rows);
        delete matcher;
    }
}

extern "C" int codezip_open_outline_matcher(
    const uint32_t *rows, int row_words, int row_count, int max_anchors, void **out_handle
) {
    if (rows == nullptr || row_count <= 0 || row_words <= row_count ||
        max_anchors <= 0 || max_anchors > 65535 || (int64_t)row_count * max_anchors > INT32_MAX ||
        out_handle == nullptr) {
        return (int)cudaErrorInvalidValue;
    }
    OutlineMatcher *matcher = new OutlineMatcher{};
    matcher->row_count = row_count;
    matcher->max_anchors = max_anchors;
    size_t row_bytes = (size_t)row_words * sizeof(uint32_t);
    size_t hit_bytes = (size_t)row_count * max_anchors * 2 * sizeof(uint64_t);
    cudaError_t error = cudaMalloc((void **)&matcher->rows, row_bytes);
    if (error == cudaSuccess) {
        error = cudaMemcpy(matcher->rows, rows, row_bytes, cudaMemcpyHostToDevice);
    }
    if (error == cudaSuccess) {
        error = cudaMalloc((void **)&matcher->anchors, (size_t)max_anchors * sizeof(uint32_t));
    }
    if (error == cudaSuccess) {
        error = cudaMalloc((void **)&matcher->hits, hit_bytes);
    }
    if (error == cudaSuccess) {
        error = cudaMalloc((void **)&matcher->counter, sizeof(int));
    }
    if (error != cudaSuccess) {
        codezip_close_outline_matcher(matcher);
        return (int)error;
    }
    *out_handle = matcher;
    return 0;
}

extern "C" int codezip_outline_intersections(
    void *opaque, const uint32_t *anchors, int anchor_count, int call_length,
    uint64_t *hits, int *out_count
) {
    OutlineMatcher *matcher = (OutlineMatcher *)opaque;
    if (matcher == nullptr || anchors == nullptr || hits == nullptr || out_count == nullptr ||
        anchor_count <= 0 || anchor_count > matcher->max_anchors) {
        return (int)cudaErrorInvalidValue;
    }
    size_t anchor_bytes = (size_t)anchor_count * sizeof(uint32_t);
    cudaError_t error = cudaMemcpy(matcher->anchors, anchors, anchor_bytes, cudaMemcpyHostToDevice);
    if (error == cudaSuccess) {
        error = cudaMemset(matcher->counter, 0, sizeof(int));
    }
    if (error == cudaSuccess) {
        int blocks, threads;
        launch_1d(matcher->row_count, &blocks, &threads);
        outline_intersections_kernel<<<dim3(blocks, anchor_count), threads>>>(
            matcher->rows, matcher->row_count, matcher->anchors, call_length, matcher->hits, matcher->counter);
        error = cudaGetLastError();
    }
    if (error == cudaSuccess) {
        error = cudaMemcpy(out_count, matcher->counter, sizeof(int), cudaMemcpyDeviceToHost);
    }
    if (error == cudaSuccess && *out_count) {
        error = cudaMemcpy(hits, matcher->hits, (size_t)*out_count * 2 * sizeof(uint64_t), cudaMemcpyDeviceToHost);
    }
    return (int)error;
}

static Env make_env(const Handle *handle) {
    Env env;
    env.tables = handle->tables;
    env.segs = handle->segs;
    env.nsegs = handle->nsegs;
    env.image = handle->image;
    env.image_len = handle->image_len;
    env.win = nullptr;
    env.context = 0;
    env.ordered_segments = handle->ordered_segments;
    return env;
}

extern "C" int codezip_probe(char *name, int name_length) {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) {
        return 0;
    }
    cudaDeviceProp prop;
    if (cudaGetDeviceProperties(&prop, 0) != cudaSuccess) {
        return 0;
    }
    if (name != nullptr && name_length > 0) {
        strncpy(name, prop.name, (size_t)name_length - 1);
        name[name_length - 1] = '\0';
    }
    return count;
}

extern "C" const char *codezip_error(int code) {
    return cudaGetErrorString((cudaError_t)code);
}

extern "C" int codezip_open(
    const int32_t *tables,
    int32_t tables_length,
    const uint8_t *image,
    int64_t image_length,
    const int64_t *segs,
    int nsegs,
    void **out_handle
) {
    if (tables_length < 0 || (tables_length && tables == nullptr) ||
        image == nullptr || image_length < 0 || segs == nullptr ||
        out_handle == nullptr || nsegs <= 0) {
        return (int)cudaErrorInvalidValue;
    }

    Handle *handle = new Handle{};
    handle->nsegs = nsegs;
    handle->image_len = image_length;
    handle->ordered_segments = true;
    int64_t previous_end = 0;
    for (int i = 0; i < nsegs; ++i) {
        const int64_t *segment = segs + (size_t)i * 4;
        int64_t start = segment[0];
        int64_t size = segment[3];
        if (start < previous_end || size <= 0 || start > INT64_MAX - size) {
            handle->ordered_segments = false;
            break;
        }
        previous_end = start + size;
    }
    size_t tables_bytes = (size_t)tables_length * sizeof(int32_t);
    size_t segs_bytes = (size_t)nsegs * sizeof(Seg);

    cudaError_t error = cudaSuccess;
    if (tables_length) {
        // SLEIGH resolution recurses through nested subtables and operands.
        cudaDeviceSetLimit(cudaLimitStackSize, 1 << 16);
        error = cudaMalloc((void **)&handle->tables, tables_bytes);
        if (error == cudaSuccess) {
            error = cudaMemcpy(
                handle->tables, tables, tables_bytes, cudaMemcpyHostToDevice);
        }
    }
    if (error == cudaSuccess && image_length) {
        error = cudaMalloc((void **)&handle->image, (size_t)image_length);
        if (error == cudaSuccess) {
            error = cudaMemcpy(
                handle->image, image, (size_t)image_length, cudaMemcpyHostToDevice);
        }
    }
    if (error == cudaSuccess) {
        error = cudaMalloc((void **)&handle->segs, segs_bytes);
    }
    if (error == cudaSuccess) {
        error = cudaMemcpy(
            handle->segs, segs, segs_bytes, cudaMemcpyHostToDevice);
    }
    if (error != cudaSuccess) {
        cudaFree(handle->tables);
        cudaFree(handle->image);
        cudaFree(handle->segs);
        delete handle;
        return (int)error;
    }
    *out_handle = handle;
    return 0;
}

extern "C" void codezip_close(void *opaque) {
    Handle *handle = (Handle *)opaque;
    if (handle == nullptr) {
        return;
    }
    cudaFree(handle->entries);
    cudaFree(handle->tables);
    cudaFree(handle->image);
    cudaFree(handle->segs);
    cudaFree(handle->scan_scratch);
    free(handle->reference_hits);
    delete handle;
}

extern "C" int codezip_check_addresses(
    void *opaque, int64_t start, int count, uint8_t *avail
) {
    Handle *handle = (Handle *)opaque;
    if (handle == nullptr || count < 0 || (count > 0 && avail == nullptr)) {
        return (int)cudaErrorInvalidValue;
    }
    if (count == 0) {
        return 0;
    }
    Env env = make_env(handle);

    uint8_t *device = nullptr;
    cudaError_t error = cudaMalloc((void **)&device, (size_t)count);
    if (error != cudaSuccess) {
        return (int)error;
    }
    int blocks = 0;
    int threads = 0;
    launch_1d(count, &blocks, &threads);
    check_addresses_kernel<<<blocks, threads>>>(env, start, count, device);
    error = cudaGetLastError();
    if (error == cudaSuccess) {
        error = cudaMemcpy(
            avail, device, (size_t)count, cudaMemcpyDeviceToHost);
    }
    cudaFree(device);
    return (int)error;
}

extern "C" int codezip_decode_range(
    void *opaque,
    int64_t start,
    int count,
    const uint8_t *avail,
    int root,
    int64_t context_low,
    int64_t context_high,
    int pointer_size,
    uint8_t *out_status,
    uint8_t *out_type,
    uint16_t *out_length,
    int64_t *out_targets,
    uint8_t *out_kinds
) {
    Handle *handle = (Handle *)opaque;
    if (handle == nullptr || handle->tables == nullptr || count < 0 || avail == nullptr ||
        out_status == nullptr || out_type == nullptr ||
        out_length == nullptr || out_targets == nullptr ||
        out_kinds == nullptr) {
        return (int)cudaErrorInvalidValue;
    }
    if (count == 0) {
        return 0;
    }
    Env env = make_env(handle);
    uint64_t context = ((uint64_t)context_high << 32) | (uint32_t)context_low;

    uint8_t *d_avail = nullptr;
    uint8_t *d_status = nullptr;
    uint8_t *d_type = nullptr;
    uint16_t *d_length = nullptr;
    int64_t *d_targets = nullptr;
    uint8_t *d_kinds = nullptr;
    cudaError_t error = cudaMalloc((void **)&d_avail, (size_t)count);
    if (error == cudaSuccess) {
        error = cudaMalloc((void **)&d_status, (size_t)count);
    }
    if (error == cudaSuccess) {
        error = cudaMalloc((void **)&d_type, (size_t)count);
    }
    if (error == cudaSuccess) {
        error = cudaMalloc((void **)&d_length, (size_t)count * sizeof(uint16_t));
    }
    if (error == cudaSuccess) {
        error = cudaMalloc(
            (void **)&d_targets, (size_t)count * 2 * sizeof(int64_t));
    }
    if (error == cudaSuccess) {
        error = cudaMalloc((void **)&d_kinds, (size_t)count * 2);
    }
    if (error == cudaSuccess) {
        error = cudaMemcpy(
            d_avail, avail, (size_t)count, cudaMemcpyHostToDevice);
    }
    if (error == cudaSuccess) {
        int blocks = 0;
        int threads = 0;
        launch_1d(count, &blocks, &threads);
        decode_range_kernel<<<blocks, threads>>>(
            env,
            start,
            count,
            d_avail,
            root,
            context,
            pointer_size,
            d_status,
            d_type,
            d_length,
            d_targets,
            d_kinds);
        error = cudaGetLastError();
    }
    if (error == cudaSuccess) {
        error = cudaMemcpy(
            out_status, d_status, (size_t)count, cudaMemcpyDeviceToHost);
    }
    if (error == cudaSuccess) {
        error = cudaMemcpy(
            out_type, d_type, (size_t)count, cudaMemcpyDeviceToHost);
    }
    if (error == cudaSuccess) {
        error = cudaMemcpy(
            out_length, d_length, (size_t)count * sizeof(uint16_t),
            cudaMemcpyDeviceToHost);
    }
    if (error == cudaSuccess) {
        error = cudaMemcpy(
            out_targets, d_targets, (size_t)count * 2 * sizeof(int64_t),
            cudaMemcpyDeviceToHost);
    }
    if (error == cudaSuccess) {
        error = cudaMemcpy(
            out_kinds, d_kinds, (size_t)count * 2, cudaMemcpyDeviceToHost);
    }

    cudaFree(d_avail);
    cudaFree(d_status);
    cudaFree(d_type);
    cudaFree(d_length);
    cudaFree(d_targets);
    cudaFree(d_kinds);
    return (int)error;
}

extern "C" int codezip_set_reference_targets(void *opaque, const uint64_t *entries, int nentries) {
    Handle *handle = (Handle *)opaque;
    if (handle == nullptr || entries == nullptr || nentries <= 0) {
        return (int)cudaErrorInvalidValue;
    }
    uint64_t *device = nullptr;
    size_t bytes = (size_t)nentries * sizeof(uint64_t);
    cudaError_t error = cudaMalloc((void **)&device, bytes);
    if (error == cudaSuccess) {
        error = cudaMemcpy(device, entries, bytes, cudaMemcpyHostToDevice);
    }
    if (error != cudaSuccess) {
        cudaFree(device);
        return (int)error;
    }
    cudaFree(handle->entries);
    handle->entries = device;
    handle->nentries = nentries;
    return 0;
}

extern "C" int codezip_scan_references(
    void *opaque,
    int64_t start,
    int count,
    int pointer_size,
    int flow_isa,  // 0: pointers, 1: RISC-V, 2: Thumb, 3: AArch64.
    uint64_t **hits,
    int *out_count
) {
    Handle *handle = (Handle *)opaque;
    int parcels = count / 2 + ((count & 1) && !(start & 1));
    int words = count / 4 + ((unsigned)(count & 3) > (-(uint64_t)start & 3));
    int64_t capacity = flow_isa == 3 ? words :
                       flow_isa ? parcels : (int64_t)count * (pointer_size == 8 ? 2 : 1);
    if (handle == nullptr || count < 0 || handle->nentries <= 0 || (pointer_size != 4 && pointer_size != 8) ||
        hits == nullptr || out_count == nullptr || capacity > INT32_MAX || flow_isa < 0 || flow_isa > 3) {
        return (int)cudaErrorInvalidValue;
    }
    if (capacity == 0) {
        *hits = nullptr;
        *out_count = 0;
        return 0;
    }
    Env env = make_env(handle);

    size_t output_bytes = (size_t)capacity * 2 * sizeof(uint64_t);
    cudaError_t error = reserve_scan_buffer(handle, output_bytes + sizeof(int));
    if (error != cudaSuccess) {
        return (int)error;
    }
    uint64_t *d_hits = handle->scan_scratch;
    int *d_counter = (int *)(d_hits + capacity * 2);
    if (error == cudaSuccess) {
        error = cudaMemset(d_counter, 0, sizeof(int));
    }

    if (error == cudaSuccess) {
        int blocks = 0;
        int threads = 0;
        if (flow_isa == 1) {
            launch_1d(parcels, &blocks, &threads);
            uint64_t mask = pointer_size == 4 ? UINT32_MAX : UINT64_MAX;
            scan_riscv_flow_kernel<<<blocks, threads>>>(
                env, start, count, handle->entries, handle->nentries, mask, d_hits, d_counter);
        } else if (flow_isa == 2) {
            launch_1d(parcels, &blocks, &threads);
            scan_thumb_flow_kernel<<<blocks, threads>>>(
                env, start, count, handle->entries, handle->nentries, d_hits, d_counter);
        } else if (flow_isa == 3) {
            launch_1d(words, &blocks, &threads);
            scan_a64_flow_kernel<<<blocks, threads>>>(
                env, start, count, handle->entries, handle->nentries, d_hits, d_counter);
        } else {
            launch_1d(count, &blocks, &threads);
            scan_pointers_kernel<<<blocks, threads>>>(
                env, start, count, handle->entries, handle->nentries, pointer_size, d_hits, d_counter);
        }
        error = cudaGetLastError();
    }
    if (error == cudaSuccess) {
        error = cudaMemcpy(
            out_count, d_counter, sizeof(int), cudaMemcpyDeviceToHost);
    }
    if (error == cudaSuccess && *out_count > 0) {
        size_t bytes = (size_t)*out_count * 2 * sizeof(uint64_t);
        if (bytes > handle->reference_bytes) {
            uint64_t *buffer = (uint64_t *)realloc(handle->reference_hits, bytes);
            if (buffer == nullptr) {
                return (int)cudaErrorMemoryAllocation;
            }
            handle->reference_hits = buffer;
            handle->reference_bytes = bytes;
        }
        error = cudaMemcpy(handle->reference_hits, d_hits, bytes, cudaMemcpyDeviceToHost);
    }

    *hits = handle->reference_hits;
    return (int)error;
}

extern "C" int codezip_decode_thumb(
    void *opaque, int64_t start, int parcels, ThumbFlow *out
) {
    Handle *handle = (Handle *)opaque;
    if (handle == nullptr || start & 1 || parcels <= 0 || out == nullptr) {
        return (int)cudaErrorInvalidValue;
    }
    size_t bytes = (size_t)parcels * sizeof(ThumbFlow);
    cudaError_t error = reserve_scan_buffer(handle, bytes);
    if (error != cudaSuccess) {
        return (int)error;
    }
    int blocks, threads;
    launch_1d(parcels, &blocks, &threads);
    auto *device = reinterpret_cast<ThumbFlow *>(handle->scan_scratch);
    decode_thumb_kernel<<<blocks, threads>>>(make_env(handle), start, parcels, device);
    error = cudaGetLastError();
    if (error == cudaSuccess) {
        error = cudaMemcpy(out, device, bytes, cudaMemcpyDeviceToHost);
    }
    return (int)error;
}

extern "C" int codezip_decode_arm(void *opaque, int64_t start, int count, A64Flow *out, int a32) {
    Handle *handle = (Handle *)opaque;
    if (handle == nullptr || start & 3 || count <= 0 || out == nullptr) {
        return (int)cudaErrorInvalidValue;
    }
    size_t bytes = (size_t)count * sizeof(A64Flow);
    cudaError_t error = reserve_scan_buffer(handle, bytes);
    if (error != cudaSuccess) {
        return (int)error;
    }
    int blocks, threads;
    launch_1d(count, &blocks, &threads);
    auto *device = reinterpret_cast<A64Flow *>(handle->scan_scratch);
    decode_arm_kernel<<<blocks, threads>>>(make_env(handle), start, count, device, a32 != 0);
    error = cudaGetLastError();
    if (error == cudaSuccess) {
        error = cudaMemcpy(out, device, bytes, cudaMemcpyDeviceToHost);
    }
    return (int)error;
}
