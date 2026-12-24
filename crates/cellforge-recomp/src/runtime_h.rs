//! C runtime header emitted alongside generated recompiled game translation units.

pub const RECOMP_RUNTIME_H: &str = r#"#pragma once
#include <stdint.h>
#include <stddef.h>
#include <string.h>
#include <math.h>

#ifdef _MSC_VER
#define CF_ALIGN16 __declspec(align(16))
#define CF_EXPORT __declspec(dllexport)
#else
#define CF_ALIGN16 __attribute__((aligned(16)))
#define CF_EXPORT __declspec(dllexport)
#endif

// Exact layout match with Rust `#[repr(C, align(16))] pub struct PpuThreadState`.
typedef struct CF_ALIGN16 PpuThreadState {
    uint32_t vr[32][4];
    uint64_t gpr[32];
    double   fpr[32];
    uint32_t cr;
    uint32_t fpscr;
    uint32_t vscr;
    uint32_t thread_id;
    uint64_t xer;
    uint64_t lr;
    uint64_t ctr;
    uint64_t pc;
    uint64_t timebase;
} PpuThreadState;

typedef void (*CfFunc)(PpuThreadState* __restrict s, uint8_t* __restrict base, int64_t* __restrict rem, uint32_t entry_pc);

extern const uint32_t cf_text_start;
extern const uint32_t cf_text_end;
extern CfFunc cf_fn_table[];

static inline void cf_dispatch(PpuThreadState* __restrict s, uint8_t* __restrict base, int64_t* __restrict rem, uint32_t target) {
    if (target >= cf_text_start && target < cf_text_end && (target & 3u) == 0u) {
        CfFunc f = cf_fn_table[(target - cf_text_start) >> 2];
        if (f) {
            f(s, base, rem, target);
            return;
        }
    }
    s->pc = (uint64_t)target;
}

// Fast big-endian memory access on flat 4 GiB PS3 virtual address space.
static inline uint8_t cf_r8(const uint8_t* base, uint32_t ea) {
    return base[ea];
}
static inline uint16_t cf_r16(const uint8_t* base, uint32_t ea) {
    uint16_t v;
    memcpy(&v, base + ea, 2);
    return __builtin_bswap16(v);
}
static inline uint32_t cf_r32(const uint8_t* base, uint32_t ea) {
    uint32_t v;
    memcpy(&v, base + ea, 4);
    return __builtin_bswap32(v);
}
static inline uint64_t cf_r64(const uint8_t* base, uint32_t ea) {
    uint64_t v;
    memcpy(&v, base + ea, 8);
    return __builtin_bswap64(v);
}
static inline uint16_t cf_r16le(const uint8_t* base, uint32_t ea) {
    uint16_t v;
    memcpy(&v, base + ea, 2);
    return v;
}
static inline uint32_t cf_r32le(const uint8_t* base, uint32_t ea) {
    uint32_t v;
    memcpy(&v, base + ea, 4);
    return v;
}
static inline float cf_rf32(const uint8_t* base, uint32_t ea) {
    uint32_t bits = cf_r32(base, ea);
    float f;
    memcpy(&f, &bits, 4);
    return f;
}
static inline double cf_rf64(const uint8_t* base, uint32_t ea) {
    uint64_t bits = cf_r64(base, ea);
    double d;
    memcpy(&d, &bits, 8);
    return d;
}

static inline void cf_w8(uint8_t* base, uint32_t ea, uint8_t v) {
    base[ea] = v;
}
static inline void cf_w16(uint8_t* base, uint32_t ea, uint16_t v) {
    v = __builtin_bswap16(v);
    memcpy(base + ea, &v, 2);
}
static inline void cf_w32(uint8_t* base, uint32_t ea, uint32_t v) {
    v = __builtin_bswap32(v);
    memcpy(base + ea, &v, 4);
}
static inline void cf_w64(uint8_t* base, uint32_t ea, uint64_t v) {
    v = __builtin_bswap64(v);
    memcpy(base + ea, &v, 8);
}
static inline void cf_w16le(uint8_t* base, uint32_t ea, uint16_t v) {
    memcpy(base + ea, &v, 2);
}
static inline void cf_w32le(uint8_t* base, uint32_t ea, uint32_t v) {
    memcpy(base + ea, &v, 4);
}
static inline void cf_wf32(uint8_t* base, uint32_t ea, float f) {
    uint32_t bits;
    memcpy(&bits, &f, 4);
    cf_w32(base, ea, bits);
}
static inline void cf_wf64(uint8_t* base, uint32_t ea, double d) {
    uint64_t bits;
    memcpy(&bits, &d, 8);
    cf_w64(base, ea, bits);
}

// CR & XER helpers matching PowerPC-64 big-endian bit numbering.
static inline uint32_t cf_xer_so(const PpuThreadState* s) {
    return (uint32_t)((s->xer >> 31) & 1u);
}
static inline uint64_t cf_xer_ca(const PpuThreadState* s) {
    return (s->xer >> 29) & 1u;
}
static inline void cf_set_xer_ca(PpuThreadState* s, int ca) {
    if (ca) s->xer |= (1ULL << 29);
    else    s->xer &= ~(1ULL << 29);
}
static inline void cf_set_cr_field(PpuThreadState* s, uint32_t field, uint32_t val) {
    uint32_t shift = (7u - (field & 7u)) * 4u;
    s->cr = (s->cr & ~(0xFu << shift)) | ((val & 0xFu) << shift);
}
static inline void cf_cr0(PpuThreadState* s, int64_t val) {
    uint32_t f = (val < 0 ? 8u : (val > 0 ? 4u : 2u)) | cf_xer_so(s);
    cf_set_cr_field(s, 0, f);
}
static inline void cf_cmp_s64(PpuThreadState* s, uint32_t bf, int64_t a, int64_t b) {
    uint32_t f = (a < b ? 8u : (a > b ? 4u : 2u)) | cf_xer_so(s);
    cf_set_cr_field(s, bf, f);
}
static inline void cf_cmp_u64(PpuThreadState* s, uint32_t bf, uint64_t a, uint64_t b) {
    uint32_t f = (a < b ? 8u : (a > b ? 4u : 2u)) | cf_xer_so(s);
    cf_set_cr_field(s, bf, f);
}
static inline void cf_cmp_f64(PpuThreadState* s, uint32_t bf, double a, double b) {
    uint32_t f;
    if (isnan(a) || isnan(b)) f = 1u;
    else if (a < b) f = 8u;
    else if (a > b) f = 4u;
    else f = 2u;
    cf_set_cr_field(s, bf, f);
}
static inline int cf_cr_bit(const PpuThreadState* s, uint32_t bit) {
    return (int)((s->cr >> (31u - (bit & 31u))) & 1u);
}
static inline void cf_set_cr_bit(PpuThreadState* s, uint32_t bit, int val) {
    uint32_t mask = 1u << (31u - (bit & 31u));
    if (val) s->cr |= mask;
    else     s->cr &= ~mask;
}
static inline int cf_branch_cond(PpuThreadState* s, uint32_t bo, uint32_t bi) {
    int ctr_ok = 1;
    if ((bo & 4u) == 0u) {
        s->ctr -= 1u;
        ctr_ok = (bo & 2u) ? (s->ctr == 0u) : (s->ctr != 0u);
    }
    int cond_ok = (bo & 16u) != 0u;
    if (!cond_ok) {
        int bit = cf_cr_bit(s, bi);
        cond_ok = (bo & 8u) ? (bit != 0) : (bit == 0);
    }
    return ctr_ok && cond_ok;
}

// Rotate / mask helpers
static inline uint64_t cf_rotl32_dup(uint32_t x, uint32_t sh) {
    sh &= 31u;
    uint32_t r = sh ? ((x << sh) | (x >> (32u - sh))) : x;
    return ((uint64_t)r << 32) | (uint64_t)r;
}
static inline uint64_t cf_rotl64(uint64_t x, uint32_t sh) {
    sh &= 63u;
    return sh ? ((x << sh) | (x >> (64u - sh))) : x;
}
static inline uint64_t cf_mask32(uint32_t mb, uint32_t me) {
    uint64_t m1 = (~0ULL) >> (mb + 32u);
    uint64_t m2 = (~0ULL) << (31u - me);
    return (mb <= me) ? (m1 & m2) : ((m1 | m2) & 0xFFFFFFFFULL);
}
static inline uint64_t cf_mask64_mb(uint32_t mb) {
    return (~0ULL) >> (mb & 63u);
}
static inline uint64_t cf_mask64_me(uint32_t me) {
    return (~0ULL) << (63u - (me & 63u));
}
static inline uint64_t cf_mask64_range(uint32_t mb, uint32_t me) {
    uint64_t m1 = cf_mask64_mb(mb);
    uint64_t m2 = cf_mask64_me(me);
    return (mb <= me) ? (m1 & m2) : (m1 | m2);
}
static inline uint64_t cf_cntlzw(uint32_t x) {
    return x == 0u ? 32ULL : (uint64_t)__builtin_clz(x);
}
static inline uint64_t cf_cntlzd(uint64_t x) {
    return x == 0ULL ? 64ULL : (uint64_t)__builtin_clzll(x);
}
static inline uint64_t cf_mulhd(int64_t a, int64_t b) {
    return (uint64_t)(((__int128)a * (__int128)b) >> 64);
}
static inline uint64_t cf_mulhdu(uint64_t a, uint64_t b) {
    return (uint64_t)(((unsigned __int128)a * (unsigned __int128)b) >> 64);
}
static inline double cf_fctiwz(double x) {
    int32_t iv;
    if (isnan(x) || x <= -2147483648.0) iv = (int32_t)0x80000000u;
    else if (x >= 2147483647.0) iv = 0x7FFFFFFF;
    else iv = (int32_t)x;
    uint64_t bits = (uint64_t)(uint32_t)iv;
    double out;
    memcpy(&out, &bits, 8);
    return out;
}
static inline double cf_fctidz(double x) {
    int64_t iv;
    if (isnan(x) || x <= -9223372036854775808.0) iv = (int64_t)0x8000000000000000ULL;
    else if (x >= 9223372036854775808.0) iv = 0x7FFFFFFFFFFFFFFFLL;
    else iv = (int64_t)x;
    uint64_t bits = (uint64_t)iv;
    double out;
    memcpy(&out, &bits, 8);
    return out;
}
static inline double cf_fcfid(double x) {
    uint64_t bits;
    memcpy(&bits, &x, 8);
    return (double)(int64_t)bits;
}
"#;
