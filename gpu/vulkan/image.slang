#include "common.slang"

uint2 addressAt(uint offset) {
    return addSigned(uint2(args.lo, args.hi), int(offset));
}

// A window holds little-endian bytes followed by a byte per address, 0xff
// for mapped bytes and 0 for holes. Both parts include lookahead and padding.
uint wordAt(uint offset) {
    uint index = offset >> 2;
    uint shift = (offset & 3) * 8;
    uint value = data[index] >> shift;
    if (shift != 0) value |= data[index + 1] << (32 - shift);
    return value;
}

bool mapped(uint offset, uint mask = 0xffffffffu) {
    return (wordAt(args.validity + offset) & mask) == mask;
}

bool containsTarget(uint2 value) {
    uint left = 0, right = args.entries;
    while (left < right) {
        uint mid = left + (right - left) / 2;
        uint2 item = uint2(aux[mid * 2], aux[mid * 2 + 1]);
        if (all(item == value)) return true;
        if (less(item, value)) left = mid + 1;
        else right = mid;
    }
    return false;
}

uint2 truncateAddress(uint2 address) {
    if (args.width == 4) address.y = 0;
    return address;
}

uint riscvWord(uint offset, uint2 address, out uint length) {
    length = 0;
    if ((args.width == 4 && address.y != 0) || !mapped(offset, 0xffff)) return 0;
    uint word = wordAt(offset);
    if ((word & 0x1f) == 0x1f) return 0;
    if ((word & 3) != 3) {
        length = 2;
        return word & 0xffff;
    }
    if ((args.width == 4 && address.x > 0xfffffffdu) || !mapped(offset)) return 0;
    length = 4;
    return word;
}

// Split immediate fields from isa/riscv/encoding.py. The host validates
// candidate instructions with SLEIGH before using the recovered references.
bool riscvTarget(uint word, uint length, uint2 address, out uint2 target) {
    target = 0;
    int offset;
    if (length == 4) {
        switch (word & 0x7f) {
        case 0x63:
            offset = signExtend(((word >> 7) & 0x1e) | ((word >> 20) & 0x7e0) |
                                ((word << 4) & 0x800) | ((word >> 19) & 0x1000), 13);
            break;
        case 0x6f:
            offset = signExtend(((word >> 20) & 0x7fe) | ((word >> 9) & 0x800) |
                                (word & 0xff000) | ((word >> 11) & 0x100000), 21);
            break;
        case 0x67:
            if (((word >> 15) & 31) != 0) return false;
            target = truncateAddress(addSigned(uint2(0), signExtend(word >> 20, 12) & ~1));
            return true;
        default:
            return false;
        }
    } else {
        if ((word & 3) != 1) return false;
        uint funct3 = word >> 13;
        if (funct3 >= 6) {
            offset = signExtend(((word >> 2) & 6) | ((word >> 7) & 0x18) |
                                ((word << 3) & 0x20) | ((word << 1) & 0xc0) |
                                ((word >> 4) & 0x100), 9);
        } else if (funct3 == 5 || (funct3 == 1 && args.width == 4)) {
            offset = signExtend(((word >> 2) & 0xe) | ((word >> 7) & 0x10) |
                                ((word << 3) & 0x20) | ((word >> 1) & 0x40) |
                                ((word << 1) & 0x80) | ((word >> 1) & 0x300) |
                                ((word << 2) & 0x400) | ((word >> 1) & 0x800), 12);
        } else return false;
    }
    target = truncateAddress(addSigned(address, offset));
    return true;
}
