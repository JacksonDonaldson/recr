/* Constant propagation across both possible RISC-V instruction lengths. */

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

enum { MAX_VALUES = 128, REGISTERS = 32 };

typedef enum {
    NONE, KILL, PC, CALL, STOP, JUMP, ADDRESS, LOAD, ADD, SUB, SHIFT, SRLI, XOR, OR, AND,
    SHADD, SHADD_UW,
} Kind;

typedef struct {
    Kind kind;
    unsigned rd, rs1, rs2;
    uint64_t immediate;
    bool word_result;
} Operation;

typedef struct {
    size_t size;
    uint64_t values[MAX_VALUES];
} Values;

typedef struct {
    uint32_t active;
    Values registers[REGISTERS];
} Registers;

typedef struct {
    uint64_t address, target;
} Reference;

typedef struct {
    const uint64_t *targets;
    size_t target_count;
    size_t *last_seen;
    Reference *hits;
    size_t size, capacity;
} Results;

typedef int (*ReadMemory)(uint64_t address, unsigned width, uint64_t *value);

typedef struct {
    uint64_t start, file_offset, file_size, memory_size;
} Segment;

typedef struct {
    const uint8_t *image;
    const Segment *segments;
    size_t count;
    ReadMemory fallback;
} Memory;

static uint64_t signed_field(uint64_t value, unsigned width)
{
    uint64_t sign = UINT64_C(1) << (width - 1);
    return (value ^ sign) - sign;
}

static uint32_t parcel(const uint8_t *data)
{
    return data[0] | (uint32_t)data[1] << 8;
}

static Operation decode_standard(uint32_t word, unsigned xlen)
{
    unsigned opcode = word & 0x7f;
    unsigned funct3 = (word >> 12) & 7;
    unsigned rd = (word >> 7) & 31;
    unsigned rs1 = (word >> 15) & 31;
    unsigned rs2 = (word >> 20) & 31;
    uint64_t low = signed_field(word >> 20, 12);
    switch (opcode) {
    case 0x17: case 0x37:
        return (Operation){opcode == 0x17 ? PC : ADD, rd, 0, 0,
                           signed_field(word & UINT32_C(0xfffff000), 32), false};
    case 0x13: case 0x1b: {
        bool word_result = opcode == 0x1b;
        if (xlen == 64 && word_result && funct3 == 1 && word >> 26 == 2)
            return (Operation){SHADD_UW, rd, rs1, 0, (word >> 20) & 63, false};
        if (funct3 == 0)
            return (Operation){ADD, rd, rs1, 0, low, word_result};
        if ((funct3 == 1 || funct3 == 5) && word >> (word_result || xlen == 32 ? 25 : 26) == 0) {
            if (funct3 == 1)
                return (Operation){SHIFT, rd, rs1, 0, word >> 20, word_result};
            if (!word_result || xlen == 64)
                return (Operation){SRLI, rd, rs1, 0, word >> 20, word_result};
        }
        if (!word_result) {
            static const Kind bits[8] = {[4] = XOR, [6] = OR, [7] = AND};
            if (bits[funct3])
                return (Operation){bits[funct3], rd, rs1, 0, low, false};
        }
        return (Operation){.kind = KILL, .rd = rd};
    }
    case 0x33: case 0x3b:
        if (word >> 25 == 16 && (funct3 == 2 || funct3 == 4 || funct3 == 6)
            && (opcode == 0x33 || xlen == 64))
            return (Operation){opcode == 0x33 ? SHADD : SHADD_UW, rd, rs1, rs2, funct3 / 2, false};
        if (xlen == 64 && opcode == 0x3b && word >> 25 == 4 && funct3 == 0)
            return (Operation){SHADD_UW, rd, rs1, rs2, 0, false};
        if (funct3 == 0 && (word >> 25 == 0 || word >> 25 == 0x20))
            return (Operation){word >> 25 ? SUB : ADD, rd, rs1, rs2, 0, opcode == 0x3b};
        return (Operation){.kind = KILL, .rd = rd};
    case 0x67:
        if (funct3 == 0)
            return (Operation){JUMP, rd, rs1, 0, low, false};
        break;
    case 0x6f:
        return (Operation){.kind = rd == 1 || rd == 5 ? CALL : STOP, .rd = rd};
    case 0x03:
        if (funct3 != 7)
            return (Operation){LOAD, rd, rs1, 0, (word >> 20) | (funct3 << 12), false};
        break;
    case 0x23: case 0x27:
        return (Operation){ADDRESS, 0, rs1, 0, signed_field((word >> 25) << 5 | rd, 12), false};
    case 0x07:
        return (Operation){ADDRESS, 0, rs1, 0, low, false};
    case 0x2f: case 0x73:
        return (Operation){.kind = KILL, .rd = rd};
    }
    return (Operation){0};
}

static Operation decode_compressed(uint32_t word, unsigned xlen)
{
    unsigned quadrant = word & 3;
    unsigned funct3 = word >> 13;
    unsigned rd = (word >> 7) & 31;
    unsigned rs2 = (word >> 2) & 31;
    unsigned first = 8 + (rd & 7);
    unsigned second = 8 + (rs2 & 7);
    uint64_t low = signed_field(((word >> 12) & 1) << 5 | rs2, 6);
    bool high = word & 0x1000;

    if (quadrant == 1) {
        switch (funct3) {
        case 0:
            return (Operation){ADD, rd, rd, 0, low, false};
        case 1:
            if (xlen == 64)
                return (Operation){ADD, rd, rd, 0, low, true};
            return (Operation){.kind = CALL, .rd = 1};
        case 2:
            return (Operation){ADD, rd, 0, 0, low, false};
        case 3:
            if (rd != 2)
                return (Operation){ADD, rd, 0, 0, low << 12, false};
            break;
        case 4: {
            unsigned selector = (word >> 10) & 3;
            unsigned arithmetic = (word >> 5) & 3;
            if (selector == 0 && (xlen == 64 || !high))
                return (Operation){SRLI, first, first, 0, low & 63, false};
            if (selector == 2)
                return (Operation){AND, first, first, 0, low, false};
            if (selector == 3 && arithmetic == 0)
                return (Operation){SUB, first, first, second, 0, high};
            if (selector == 3 && arithmetic == 1 && high)
                return (Operation){ADD, first, first, second, 0, true};
            return (Operation){.kind = KILL, .rd = first};
        }
        case 5:
            return (Operation){.kind = STOP};
        }
    } else if (quadrant == 2) {
        if (funct3 == 0)
            return (Operation){SHIFT, rd, rd, 0, low & (xlen - 1), false};
        if (funct3 == 4) {
            if (rs2)
                return (Operation){ADD, rd, high ? rd : 0, rs2, 0, false};
            if (rd)
                return (Operation){JUMP, high, rd, 0, 0, false};
        }
        if (funct3 == 2 || (funct3 == 3 && xlen == 64))
            return (Operation){.kind = KILL, .rd = rd};
    } else if (quadrant == 0) {
        unsigned narrow = ((word >> 7) & 0x38) | ((word >> 4) & 4) | ((word << 1) & 0x40);
        unsigned wide = ((word >> 7) & 0x38) | ((word << 1) & 0xc0);
        switch (funct3) {
        case 0:
            return (Operation){.kind = KILL, .rd = second};
        case 2:
            return (Operation){LOAD, second, first, 0, narrow | (2 << 12), false};
        case 3:
            if (xlen == 64)
                return (Operation){LOAD, second, first, 0, wide | (3 << 12), false};
            return (Operation){ADDRESS, 0, first, 0, narrow, false};
        case 6:
            return (Operation){ADDRESS, 0, first, 0, narrow, false};
        case 7:
            return (Operation){ADDRESS, 0, first, 0, xlen == 32 ? narrow : wide, false};
        case 1: case 5:
            return (Operation){ADDRESS, 0, first, 0, wide, false};
        }
    }
    return (Operation){0};
}

static bool insert(Values *set, uint64_t value)
{
    for (size_t i = 0; i < set->size; ++i)
        if (set->values[i] == value)
            return true;
    if (set->size == MAX_VALUES)
        return false;
    set->values[set->size++] = value;
    return true;
}

static void copy_values(Values *destination, const Values *source)
{
    destination->size = source->size;
    memcpy(destination->values, source->values, source->size * sizeof(uint64_t));
}

static bool merge(Values *destination, const Values *source)
{
    for (size_t i = 0; i < source->size; ++i)
        if (!insert(destination, source->values[i]))
            return false;
    return true;
}

static const Values *register_values(const Registers *state, unsigned reg)
{
    static const Values zero = {1, {0}};
    static const Values empty = {0, {0}};
    if (!reg)
        return &zero;
    return state->active & (UINT32_C(1) << reg) ? &state->registers[reg] : &empty;
}

static bool record(Results *out, size_t offset, uint64_t address, uint64_t value)
{
    if (!out->target_count || value < out->targets[0] || value > out->targets[out->target_count - 1])
        return true;
    size_t low = 0, high = out->target_count;
    while (low < high) {
        size_t middle = low + (high - low) / 2;
        if (out->targets[middle] < value)
            low = middle + 1;
        else
            high = middle;
    }
    if (low == out->target_count || out->targets[low] != value || out->last_seen[low] == offset + 1)
        return true;
    out->last_seen[low] = offset + 1;
    if (out->size == out->capacity) {
        if (out->capacity > SIZE_MAX / sizeof(Reference) / 2)
            return false;
        size_t capacity = out->capacity ? 2 * out->capacity : 256;
        Reference *hits = realloc(out->hits, capacity * sizeof(*hits));
        if (!hits)
            return false;
        out->hits = hits;
        out->capacity = capacity;
    }
    out->hits[out->size++] = (Reference){address, value};
    return true;
}

static int load(const Memory *memory, uint64_t address, unsigned width, uint64_t *value)
{
    if (!memory->count)
        return memory->fallback(address, width, value);
    size_t low = 0, high = memory->count;
    while (low < high) {
        size_t middle = low + (high - low) / 2;
        if (memory->segments[middle].start <= address)
            low = middle + 1;
        else
            high = middle;
    }
    if (!low)
        return 0;

    uint64_t bits = 0;
    unsigned read = 0;
    for (size_t index = low - 1; index < memory->count; ++index) {
        const Segment *segment = &memory->segments[index];
        if (address < segment->start || address - segment->start >= segment->memory_size)
            return 0;
        uint64_t offset = address - segment->start;
        uint64_t available = segment->memory_size - offset;
        unsigned chunk = available < width - read ? (unsigned)available : width - read;
        for (unsigned i = 0; i < chunk && offset + i < segment->file_size; ++i) {
            uint64_t byte = memory->image[segment->file_offset + offset + i];
            bits |= byte << (8 * (read + i));
        }
        read += chunk;
        if (read == width) {
            *value = bits;
            return 1;
        }
        if (address > UINT64_MAX - chunk)
            return 0;
        address += chunk;
    }
    return 0;
}

static bool apply(Operation op, const Registers *state, const Values *gp,
                  uint64_t start, size_t offset, unsigned length, uint64_t mask,
                  const Memory *memory, Values *result, Results *out)
{
    uint64_t address = start + offset;
    if (op.kind == PC)
        return insert(result, (address + op.immediate) & mask);
    if (op.kind == CALL || op.kind == STOP)
        return insert(result, (address + length) & mask);
    if (op.kind == KILL)
        return true;

    const Values *left = register_values(state, op.rs1);
    const Values *right = register_values(state, op.rs2);
    Values with_gp_left, with_gp_right;
    if (op.rs1 == 3) {
        copy_values(&with_gp_left, left);
        if (!merge(&with_gp_left, gp))
            return false;
        left = &with_gp_left;
    }
    if (op.rs2 == 3) {
        copy_values(&with_gp_right, right);
        if (!merge(&with_gp_right, gp))
            return false;
        right = &with_gp_right;
    }
    if (op.kind == JUMP || op.kind == ADDRESS || op.kind == LOAD) {
        unsigned load_kind = op.kind == LOAD ? op.immediate >> 12 : 0;
        unsigned width = 1u << (load_kind & 3);
        uint64_t displacement = op.kind == LOAD ? signed_field(op.immediate & 0xfff, 12) : op.immediate;
        for (size_t i = 0; i < left->size; ++i) {
            uint64_t target = (left->values[i] + displacement) & mask;
            if (op.kind == JUMP)
                target &= ~UINT64_C(1);
            if (!record(out, offset, address, target))
                return false;
            if (op.kind == LOAD) {
                uint64_t value;
                int loaded = load(memory, target, width, &value);
                if (loaded < 0)
                    return false;
                if (loaded && !insert(result, (load_kind < 4 ? signed_field(value, width * 8) : value) & mask))
                    return false;
            }
        }
        return op.kind != JUMP || insert(result, (address + length) & mask);
    }
    for (size_t i = 0; i < left->size; ++i) {
        uint64_t lhs = left->values[i];
        for (size_t j = 0; j < right->size; ++j) {
            uint64_t rhs = right->values[j], value;
            switch (op.kind) {
            case ADD: value = lhs + rhs + op.immediate; break;
            case SUB: value = lhs - rhs; break;
            case SHIFT: value = lhs << op.immediate; break;
            case SHADD: value = (lhs << op.immediate) + rhs; break;
            case SHADD_UW: value = ((lhs & UINT32_MAX) << op.immediate) + rhs; break;
            case SRLI: value = (op.word_result ? (uint32_t)lhs : lhs) >> op.immediate; break;
            case XOR: value = lhs ^ op.immediate; break;
            case OR: value = lhs | op.immediate; break;
            case AND: value = lhs & op.immediate; break;
            default: return false;
            }
            if (op.word_result)
                value = signed_field((uint32_t)value, 32);
            if (!insert(result, value & mask))
                return false;
        }
    }
    return true;
}

static bool scan(const uint8_t *data, size_t size, uint64_t start, unsigned xlen,
                 const Values *gp, const Memory *memory, Registers *banks, Results *out)
{
    const uint32_t preserved = UINT32_C(0x0ffc031c);
    const uint64_t mask = xlen == 32 ? UINT32_MAX : UINT64_MAX;
    Registers *pending[3] = {&banks[0], &banks[1], &banks[2]};
    for (unsigned i = 0; i < 3; ++i)
        pending[i]->active = 0;

    for (size_t offset = start & 1, slot = 0; offset + 2 <= size; offset += 2, slot = (slot + 1) % 3) {
        Registers *state = pending[slot];
        uint32_t word = parcel(data + offset);
        unsigned length = (word & 3) == 3 ? 4 : 2;
        if (!word || (word & 0x1f) == 0x1f || offset + length > size) {
            state->active = 0;
            continue;
        }
        Operation op;
        if (length == 4) {
            word |= parcel(data + offset + 2) << 16;
            op = decode_standard(word, xlen);
        } else {
            op = decode_compressed(word, xlen);
        }
        if (op.kind != NONE) {
            Values result;
            result.size = 0;
            if (!apply(op, state, gp, start, offset, length, mask, memory, &result, out))
                return false;
            if (op.rd)
                for (size_t i = 0; i < result.size; ++i)
                    if (!record(out, offset, start + offset, result.values[i]))
                        return false;
            if (op.kind == STOP || (op.kind == JUMP && op.rd != 1 && op.rd != 5)) {
                state->active = 0;
                continue;
            }
            if (op.kind == CALL || op.kind == JUMP)
                state->active &= preserved;
            if (op.rd) {
                uint32_t bit = UINT32_C(1) << op.rd;
                if (result.size) {
                    copy_values(&state->registers[op.rd], &result);
                    state->active |= bit;
                } else {
                    state->active &= ~bit;
                }
            }
        }
        // Only the aligned starts one and two parcels ahead can be pending.
        unsigned next = (slot + length / 2) % 3;
        Registers *destination = pending[next];
        if (!destination->active) {
            pending[next] = state;
            pending[slot] = destination;
            continue;
        }
        for (uint32_t active = state->active; active; active &= active - 1) {
            unsigned reg = (unsigned)__builtin_ctz(active);
            uint32_t bit = UINT32_C(1) << reg;
            if (destination->active & bit) {
                if (!merge(&destination->registers[reg], &state->registers[reg]))
                    return false;
            } else {
                copy_values(&destination->registers[reg], &state->registers[reg]);
                destination->active |= bit;
            }
        }
        state->active = 0;
    }
    return true;
}

int recr_riscv_references(const uint8_t *data, size_t size, uint64_t start, unsigned xlen,
                          const uint64_t *targets, size_t target_count, const uint64_t *gp_values, size_t gp_count,
                          const uint8_t *image, const Segment *segments, size_t segment_count,
                          ReadMemory read_memory, Reference **hits, size_t *hit_count)
{
    if (gp_count > MAX_VALUES)
        return 0;
    Values gp = {.size = gp_count};
    memcpy(gp.values, gp_values, gp_count * sizeof(*gp_values));
    Results out = {.targets = targets, .target_count = target_count};
    out.last_seen = calloc(target_count, sizeof(*out.last_seen));
    if (!out.last_seen)
        return 0;
    Memory memory = {image, segments, segment_count, read_memory};
    Registers *banks = malloc(3 * sizeof(*banks));
    bool complete = banks && scan(data, size, start, xlen, &gp, &memory, banks, &out);
    free(banks);
    free(out.last_seen);
    if (!complete) {
        free(out.hits);
        return 0;
    }
    *hits = out.hits;
    *hit_count = out.size;
    return 1;
}

void recr_riscv_free_references(Reference *hits)
{
    free(hits);
}
