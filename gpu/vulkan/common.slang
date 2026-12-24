// The Vulkan 1.1 minimum is four storage buffers per shader stage. Operate
// on uint words throughout, including on devices without shaderInt64.
[[vk::binding(0)]] StructuredBuffer<uint> data;
[[vk::binding(1)]] StructuredBuffer<uint> tables;
[[vk::binding(2)]] StructuredBuffer<uint> aux;
[[vk::binding(3)]] RWStructuredBuffer<uint> result;

struct Params {
    uint count;
    uint first;
    uint lo;
    uint hi;
    uint validity;
    uint width;
    uint entries;
    uint root;
    uint contextLo;
    uint contextHi;
    uint recipes;
};
[[vk::push_constant]] ConstantBuffer<Params> args;

uint2 addSigned(uint2 value, int delta) {
    uint low = value.x + uint(delta);
    return uint2(low, value.y + uint(delta < 0 ? -1 : 0) + uint(low < value.x));
}

bool less(uint2 left, uint2 right) {
    return left.y < right.y || (left.y == right.y && left.x < right.x);
}

int signExtend(uint value, uint bits) {
    return int(value << (32 - bits)) >> (32 - bits);
}

void recordHit(uint2 key, uint2 value) {
    uint slot;
    InterlockedAdd(result[0], 1u, slot);
    uint pos = 1 + slot * 4;
    result[pos] = key.x;
    result[pos + 1] = key.y;
    result[pos + 2] = value.x;
    result[pos + 3] = value.y;
}
