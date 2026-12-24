// Batched signature matching and dependence checks for the shared outliner.
#include "common.slang"

void setBit(inout uint2 mask, uint index) {
    mask[index >> 5] |= 1u << (index & 31);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void intersections(uint3 id : SV_DispatchThreadID) {
    uint i = args.first + id.x;
    if (i >= args.count) return;
    uint rowCount = args.lo, callLength = args.hi;
    uint anchor = tables[i / rowCount], other = i % rowCount;
    uint begin = data[anchor], end = data[anchor + 1];
    uint right = data[other], rightEnd = data[other + 1];
    uint sharedBytes = 0;
    uint2 mask = 0;
    // Only anchors of up to 64 distinct encodings are submitted. The
    // compared signature can be wider. Encoding IDs include their length.
    for (uint left = begin; left < end && right < rightEnd; ++left) {
        uint encoding = data[left];
        while (right < rightEnd && data[right] < encoding) ++right;
        if (right < rightEnd && data[right] == encoding) {
            setBit(mask, left - begin);
            sharedBytes += encoding & 255;
            ++right;
        }
    }
    if (sharedBytes > callLength) recordHit(uint2(other, anchor), mask);
}

uint2 pairAt(uint ix) {
    return uint2(data[ix], data[ix + 1]);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void conflicts(uint3 id : SV_DispatchThreadID) {
    uint i = args.first + id.x;
    if (i >= args.count) return;
    uint row = i * 8, position = data[row], block = row - position * 8;
    uint2 mask = 0;
    uint2 reads = pairAt(row + 4), writes = pairAt(row + 6);
    for (uint earlier = 0; earlier < position; ++earlier) {
        uint gap = block + earlier * 8;
        if (data[row + 2] != 0 || data[gap + 2] != 0 ||
            any((pairAt(gap + 6) & (reads | writes)) != 0) ||
            any((pairAt(gap + 4) & writes) != 0)) {
            setBit(mask, earlier);
        }
    }
    result[2 * i] = mask.x;
    result[2 * i + 1] = mask.y;
}

// Row and site layout from _pack_stack_function and _check_outline_regions.
// Every path must kill the call's stack slot before it can be read. Unknown
// state rejects the site. A walk exceeding fixed storage goes to the CPU.
static const uint KEEP = 0, ADJUST = 1, PUSH = 2, POP = 3, POP_FRAME = 4;
static const uint LEAVE = 5, SET_FRAME = 6, RESTORE_STACK = 7, CLEAR_FRAME = 8;
static const uint READS = 1, WRITES = 2, UNTRACKED = 4, DEFER = 8;
static const uint RETURN = 16, CALL = 32, HAS_SUCCESSORS = 64, FAR_RETURN = 128;
static const uint LIVE = 0, DEAD = 1, CPU = 2;
static const uint2 UNKNOWN_RBP = uint2(0, 0x80000000u);

struct Position {
    uint pc;
    uint2 rsp;
    uint2 rbp;
};

bool signedLess(uint2 a, uint2 b) {
    return int(a.y) < int(b.y) || (a.y == b.y && a.x < b.x);
}

bool overlaps(uint2 start, uint2 end, uint2 low, uint2 high) {
    return signedLess(start, high) && signedLess(low, end);
}

uint walkSlot(uint site) {
    uint rows = aux[site] * 8;
    uint blockStart = aux[site + 1], blockEnd = aux[site + 2];
    uint windowStart = aux[site + 3], windowEnd = aux[site + 4];
    int order = int(aux[site + 5]), width = int(args.lo);
    uint2 high = addSigned(uint2(0), int(aux[site + 6]));
    uint2 low = addSigned(high, -width);
    uint2 rbp = aux[site + 7] == 0x80000000u ? UNKNOWN_RBP : addSigned(uint2(0), int(aux[site + 7]));
    Position pending[16], visited[32] = {};
    uint numPending = 1, numVisited = 0, steps = 0;
    pending[0] = {windowEnd, high, rbp};

    while (numPending > 0) {
        Position state = pending[--numPending];
        bool seen = false;
        for (uint j = 0; j < numVisited; ++j) {
            Position prior = visited[j];
            if (prior.pc == state.pc && all(prior.rsp == state.rsp) && all(prior.rbp == state.rbp)) {
                seen = true;
                break;
            }
        }
        if (seen) continue;
        if (numVisited == 32) return CPU;
        visited[numVisited++] = state;
        for (uint pc = state.pc; ; ++pc) {
            if (++steps > 256) return CPU;
            if (pc == windowStart) {
                if (any(state.rsp != high)) return LIVE;
                break;
            }
            uint index = pc;
            if (order >= 0 && pc >= blockStart && pc < blockEnd)
                index = tables[uint(order) + pc - blockStart];
            uint row = rows + 8 * index;
            uint op = data[row], base = data[row + 2], flags = data[row + 5];
            int amount = int(data[row + 1]);
            if ((flags & DEFER) != 0) return CPU;
            if ((flags & UNTRACKED) != 0) return LIVE;
            if (base != 0) {
                uint2 origin = base == 1 ? state.rsp : state.rbp;
                if (all(origin == UNKNOWN_RBP)) return LIVE;
                uint2 start = addSigned(origin, int(data[row + 3]));
                uint2 end = addSigned(start, int(data[row + 4]));
                if (overlaps(start, end, low, high)) {
                    if ((flags & READS) != 0 || (flags & WRITES) == 0) return LIVE;
                    if (!signedLess(low, start) && !signedLess(end, high)) break;
                }
            }

            bool popOverlaps = overlaps(state.rsp, addSigned(state.rsp, width), low, high);
            if ((flags & RETURN) != 0) {
                if ((flags & FAR_RETURN) != 0 || popOverlaps) return LIVE;
                break;
            }
            if ((flags & CALL) != 0) {
                if (any(state.rsp != high)) return LIVE;
                break;
            }
            if (op == PUSH && all(state.rsp == high)) break;
            if ((op == POP || op == POP_FRAME) && popOverlaps) return LIVE;
            if (op == LEAVE && (all(state.rbp == UNKNOWN_RBP) ||
                overlaps(state.rbp, addSigned(state.rbp, width), low, high))) return LIVE;
            switch (op) {
                case KEEP: break;
                case ADJUST:
                case PUSH:
                case POP: state.rsp = addSigned(state.rsp, amount); break;
                case POP_FRAME: state.rsp = addSigned(state.rsp, amount); state.rbp = UNKNOWN_RBP; break;
                case LEAVE: state.rsp = addSigned(state.rbp, amount); state.rbp = UNKNOWN_RBP; break;
                case SET_FRAME: state.rbp = state.rsp; break;
                case RESTORE_STACK:
                    if (all(state.rbp == UNKNOWN_RBP)) return LIVE;
                    state.rsp = state.rbp;
                    break;
                case CLEAR_FRAME: state.rbp = UNKNOWN_RBP; break;
                default: return LIVE;
            }
            if ((flags & HAS_SUCCESSORS) != 0) {
                if (int(data[row + 6]) < 0) return LIVE;
                uint count = int(data[row + 7]) < 0 ? 1 : 2;
                if (numPending + count > 16) return CPU;
                if (count == 2) pending[numPending++] = {data[row + 7], state.rsp, state.rbp};
                pending[numPending++] = {data[row + 6], state.rsp, state.rbp};
                break;
            }
        }
    }
    return DEAD;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void stackSlots(uint3 id : SV_DispatchThreadID) {
    uint i = args.first + id.x;
    if (i < args.count) result[i] = walkSlot(i * 8);
}

// Each workgroup owns a function. Iterate from all dead, using separate
// generations so successors always refer to the preceding round.
static const uint MAX_BLOCKS = 1024;
groupshared uint live[2 * MAX_BLOCKS];
groupshared uint changed;

bool liveAfter(uint row, uint base) {
    if (data[row + 1] != 0) return true;
    int left = int(data[row + 2]), right = int(data[row + 3]);
    return (left >= 0 && live[base + uint(left)] != 0) || (right >= 0 && live[base + uint(right)] != 0);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void linkLiveness(uint3 group : SV_GroupID, uint lane : SV_GroupIndex) {
    uint function = args.first + group.x;
    uint start = tables[function], count = tables[function + 1] - start;
    if (count <= MAX_BLOCKS) {
        for (uint i = lane; i < count; i += 64) live[i] = 0;
        uint current = 0;
        for (uint round = 0; round < 64; ++round) {
            if (lane == 0) changed = 0;
            GroupMemoryBarrierWithGroupSync();
            bool update = false;
            for (uint i = lane; i < count; i += 64) {
                uint row = (start + i) * 4;
                uint value = uint(data[row] == 1 || (data[row] == 0 && liveAfter(row, current)));
                live[MAX_BLOCKS - current + i] = value;
                update = update || value != live[current + i];
            }
            if (update) InterlockedOr(changed, 1u);
            GroupMemoryBarrierWithGroupSync();
            if (changed == 0) {
                for (uint i = lane; i < count; i += 64)
                    result[start + i] = uint(liveAfter((start + i) * 4, current));
                return;
            }
            // All lanes must read the vote before the leader resets it.
            GroupMemoryBarrierWithGroupSync();
            current = MAX_BLOCKS - current;
        }
    }
    for (uint i = lane; i < count; i += 64) result[start + i] = 2;
}
