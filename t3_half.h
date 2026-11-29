// t3_half.h — переносимое половинное FP16<->FP32 (без __fp16: MSVC/x86 не имеют).
// Формат: IEEE 754 binary16. f2f — точное; f2h — round-to-nearest-even.
#ifndef T3_HALF_H
#define T3_HALF_H
#include <stdint.h>
#include <string.h>

static inline float t3_f2f(uint16_t h) {
    uint32_t s = (uint32_t)(h & 0x8000u) << 16;
    uint32_t e = (h >> 10) & 0x1Fu;
    uint32_t m = h & 0x3FFu;
    uint32_t f;
    if (e == 0) {
        if (m == 0) { f = s; }
        else {  // субнормаль: m * 2^-24
            float r = (float)m * 5.9604644775390625e-8f;
            return (h & 0x8000u) ? -r : r;
        }
    } else if (e == 31) {
        f = s | 0x7F800000u | (m << 13);
    } else {
        f = s | ((e + 112u) << 23) | (m << 13);
    }
    float r; memcpy(&r, &f, 4); return r;
}

static inline uint16_t t3_f2h(float x) {
    uint32_t f; memcpy(&f, &x, 4);
    uint16_t s = (uint16_t)((f >> 16) & 0x8000u);
    int e = (int)((f >> 23) & 0xFFu) - 127 + 15;
    uint32_t m = f & 0x7FFFFFu;
    if (e <= 0) {                       // ноль/субнормаль
        if (e < -10) return s;
        m |= 0x800000u;
        int sh = 14 - e;
        uint32_t m10 = m >> sh;
        uint32_t rem = m & ((1u << sh) - 1u);
        uint32_t half = 1u << (sh - 1);
        if (rem > half || (rem == half && (m10 & 1))) m10 += 1;
        return (uint16_t)(s | m10);
    }
    if (e >= 31) return (uint16_t)(s | 0x7C00u);   // inf
    uint32_t m13 = m >> 13;
    uint32_t rem = m & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (m13 & 1))) m13 += 1;
    if (m13 == 0x400u) { m13 = 0; e += 1; if (e >= 31) return (uint16_t)(s | 0x7C00u); }
    return (uint16_t)(s | ((uint16_t)e << 10) | (uint16_t)m13);
}

#endif
