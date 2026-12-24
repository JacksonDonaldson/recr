// Interpreter for the flattened SLEIGH data in gpu/tables.py. Unhandled
// expressions, nested patterns and deeper trees defer to the scalar resolver.
static const uint NODES = 1, PAIRS = 2, PCHILD = 3, NCHILD = 4, PATTERNS = 5;
static const uint BLOCKS = 6, WORDS = 7, CTORS = 8, OPERANDS = 9, CTX = 10;
static const uint INSTRS = 11, SUBTABLES = 12, BUILD = 13;
static const uint MAX_DEPTH = 12, MAX_OPERANDS = 16;
static const int NO_MATCH = -1, DEFER = -2;

struct Window {
    uint start;
    uint available;

    uint byteAt(uint pos) {
        if (pos >= available) return 0;
        return wordAt(start + pos) & 255;
    }

    uint bigEndian(uint pos) {
        if (pos >= available) return 0;
        uint x = wordAt(start + pos);
        if (available - pos < 4) x &= (1u << ((available - pos) * 8)) - 1;
        return (x << 24) | ((x << 8) & 0xff0000) | ((x >> 8) & 0xff00) | (x >> 24);
    }
};

// In SLEIGH the first context word contains the most significant bits.
uint contextWord(uint2 context, uint pos) {
    if (pos >= 8) return 0;
    uint shift = (pos & 3) * 8;
    uint value = context[pos >> 2] << shift;
    if (pos < 4 && shift != 0) value |= context.y >> (32 - shift);
    return value;
}

uint extractBits(uint value, uint bitOffset, uint size) {
    return (value << (bitOffset & 7)) >> (32 - size);
}

int matchBlock(uint pattern, Window win, uint base, uint2 context) {
    uint kind = tables[pattern];
    if (kind > 1) return DEFER;
    uint b = tables[BLOCKS] + tables[pattern + 1] * 4;
    int nonzero = int(tables[b + 3]);
    if (nonzero <= 0) return int(nonzero == 0);
    uint words = tables[WORDS] + tables[b + 1] * 2;
    uint count = tables[b + 2];
    for (uint i = 0; i < count; ++i) {
        uint pos = tables[b] + i * 4;
        uint value = kind == 0 ? win.bigEndian(base + pos) : contextWord(context, pos);
        if ((value & tables[words + 2 * i]) != tables[words + 2 * i + 1]) return 0;
    }
    return 1;
}

int matchPattern(uint index, Window win, uint base, uint2 context) {
    uint pattern = tables[PATTERNS] + index * 4;
    uint kind = tables[pattern];
    if (kind <= 1) return matchBlock(pattern, win, base, context);
    if (kind > 3) return DEFER;
    uint children = tables[PCHILD] + tables[pattern + 2];
    uint count = tables[pattern + 3];
    bool combine = kind == 2;
    for (uint i = 0; i < count; ++i) {
        uint child = tables[PATTERNS] + tables[children + i] * 4;
        int matched = matchBlock(child, win, base, context);
        if (matched == DEFER || (matched == 1) != combine) return matched;
    }
    return int(combine);
}

int decision(uint subtable, Window win, uint base, uint2 context) {
    uint st = tables[SUBTABLES] + subtable * 3;
    uint node = tables[st];
    if (int(node) < 0) return NO_MATCH;
    for (;;) {
        uint n = tables[NODES] + node * 7;
        uint size = tables[n + 1];
        if (size == 0) {
            uint pairs = tables[PAIRS] + tables[n + 5] * 2;
            uint count = tables[n + 6];
            for (uint i = 0; i < count; ++i) {
                int matched = matchPattern(tables[pairs + i * 2], win, base, context);
                if (matched == DEFER) return DEFER;
                if (matched == 1) {
                    uint id = tables[pairs + i * 2 + 1];
                    if (id >= tables[st + 2]) return NO_MATCH;
                    return int(tables[st + 1] + id);
                }
            }
            return NO_MATCH;
        }
        uint start = tables[n];
        if ((start & 7) + size > 32) return DEFER;
        uint raw = tables[n + 2] != 0 ? contextWord(context, start >> 3) : win.bigEndian(base + (start >> 3));
        uint selector = extractBits(raw, start, size);
        if (selector >= tables[n + 4]) return NO_MATCH;
        node = tables[tables[NCHILD] + tables[n + 3] + selector];
    }
}

// The supplied x86 tables update context from constants, one-byte operand
// fields (optionally inverted), and context fields XORed with a constant.
// Evaluate only these exact programs. RISC-V needs no context updates.
bool contextValue(uint program, uint ctor, Window win, uint base, uint2 context, out uint value) {
    value = 0;
    uint length = tables[program];
    uint op = program + 1;
    if (length == 1 && tables[op] == 0) {
        value = tables[op + 1];
        return true;
    }
    if (length == 3 && tables[op] == 2 && tables[op + 9] == 0 && tables[op + 18] == 14) {
        uint start = tables[op + 2], bits = tables[op + 3] - start + 1;
        if (tables[op + 1] != 0 || bits == 0 || (start & 7) + bits > 32) return false;
        value = extractBits(contextWord(context, start >> 3), start, bits) ^ tables[op + 10];
        return true;
    }
    if (tables[op] != 4 || !(length == 1 || (length == 2 && tables[op + 9] == 6))) return false;
    uint index = tables[op + 1];
    if (index >= tables[ctor + 2]) return false;
    uint operand = tables[OPERANDS] + (tables[ctor + 1] + index) * 6;
    if (int(tables[operand]) >= 0 || int(tables[operand + 4]) < 0) return false;
    uint definition = tables[INSTRS] + tables[operand + 4];
    if (tables[definition] != 1) return false;
    uint token = definition + 1;
    if (tables[token] == 0) {
        value = tables[token + 1];
    } else if (tables[token] == 1 && tables[token + 2] == 0 && tables[token + 5] == tables[token + 6]) {
        uint bits = tables[token + 4] - tables[token + 3] + 1;
        uint shift = tables[token + 7];
        if (bits == 0 || bits > 8 || shift > 7) return false;
        uint pos = base + tables[operand + 1] + tables[token + 5];
        value = (win.byteAt(pos) >> shift) & ((1u << bits) - 1);
    } else return false;
    if (length == 2) value = ~value;
    return true;
}

struct Frame {
    uint id;
    uint base;
    uint2 context;
    uint next;
    uint end;
    uint typeClass;
    uint relative;
    uint opcodes;
};

bool beginFrame(uint id, Window win, uint base, uint2 context, out Frame frame) {
    frame = {};
    uint c = tables[CTORS] + id * 9;
    if (tables[c + 2] > MAX_OPERANDS) return false;
    uint operations = tables[CTX] + tables[c + 3] * 4;
    for (uint i = 0; i < tables[c + 4]; ++i) {
        uint op = operations + i * 4;
        uint word = tables[op], shift = tables[op + 1], mask = tables[op + 2];
        uint value;
        if (word > 1 || shift >= 32 ||
            !contextValue(tables[INSTRS] + tables[op + 3], c, win, base, context, value)) return false;
        context[word] = (context[word] & ~mask) | ((value << shift) & mask);
    }
    frame = {id, base, context, 0, base + tables[c], tables[c + 5], 0, tables[c + 6]};
    return true;
}

// The explicit stack stores constructor-local context and completed operands.
// An operand packs an absolute window offset and its length into two halves.
// Resolve children before placing the next offset-dependent sibling.
int resolve(Window win, bool needRecipe, out Frame resolved) {
    resolved = {};
    Frame stack[MAX_DEPTH] = {};
    uint operands[MAX_DEPTH * MAX_OPERANDS] = {};
    uint depth = 0;
    uint subtable = args.root, base = 0;
    uint2 context = uint2(args.contextHi, args.contextLo);
    bool enter = true;
    for (uint step = 0; step < 512; ++step) {
        if (enter) {
            int id = decision(subtable, win, base, context);
            if (id < 0) return id;
            if (depth == 0 && needRecipe && tables[args.recipes + uint(id) * 4] == 0) return DEFER;
            Frame child;
            if (!beginFrame(uint(id), win, base, context, child)) return DEFER;
            stack[depth] = child;
            enter = false;
        }
        Frame frame = stack[depth];
        uint c = tables[CTORS] + frame.id * 9;
        uint index = frame.next;
        if (index < tables[c + 2]) {
            uint op = tables[OPERANDS] + (tables[c + 1] + index) * 6;
            uint pos = frame.base + tables[op + 1];
            int from = int(tables[op]);
            if (from >= 0) {
                if (uint(from) >= index) return DEFER;
                uint prior = operands[depth * MAX_OPERANDS + uint(from)];
                pos = (prior & 0xffff) + (prior >> 16);
            }
            int relative = int(tables[op + 5]);
            if (relative >= 0 && frame.relative == 0) {
                uint ref = uint(relative) >> 1;
                if (ref >= index) return DEFER;
                stack[depth].relative = operands[depth * MAX_OPERANDS + ref];
            }
            stack[depth].next = index + 1;
            if (pos > 30000) return DEFER;
            if (int(tables[op + 3]) >= 0) {
                if (++depth >= MAX_DEPTH) return DEFER;
                subtable = tables[op + 3];
                base = pos;
                context = frame.context;
                enter = true;
            } else {
                uint length = tables[op + 2];
                if (length > 0xffff) return DEFER;
                operands[depth * MAX_OPERANDS + index] = pos | (length << 16);
                stack[depth].end = max(frame.end, pos + length);
            }
            continue;
        }
        if (depth == 0) {
            resolved = frame;
            return 0;
        }
        --depth;
        uint finished = stack[depth].next - 1;
        operands[depth * MAX_OPERANDS + finished] = frame.base | ((frame.end - frame.base) << 16);
        stack[depth].end = max(stack[depth].end, frame.end);
        if (stack[depth].typeClass == 0) stack[depth].typeClass = frame.typeClass;
        if (stack[depth].relative == 0) stack[depth].relative = frame.relative;
        uint parent = tables[CTORS] + stack[depth].id * 9;
        uint build = tables[BUILD] + tables[parent + 7];
        for (uint j = 0; j < tables[parent + 8]; ++j) {
            if (tables[build + j] == finished) stack[depth].opcodes |= frame.opcodes;
        }
    }
    return DEFER;
}
