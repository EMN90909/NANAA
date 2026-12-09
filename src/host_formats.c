/* SPDX-License-Identifier: MIT
 * Pure C11 POSIX I/O, SHA-256, NQON/NQONL/NQSV/NQNX G1 & transformer runtime for NANAA.
 * Zero C++ dependencies. Uses Noqeri-emitted nanaa_noqeri_fnv1a_64 / validate_nqnx_header / ternary_matvec. */
#define _POSIX_C_SOURCE 200809L
#include "nanaa.h"
#include "nanaa_kernels.h"

#include <brotli/decode.h>
#include <ctype.h>
#include <dlfcn.h>
#include <errno.h>
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

extern uint64_t nanaa_noqeri_fnv1a_64(const uint8_t* data, size_t len);
extern int nanaa_noqeri_validate_nqnx_header(const uint8_t* buf, size_t len);
extern int nanaa_noqeri_validate_b158(const uint8_t* packed, size_t bytes, size_t count);
extern int nanaa_noqeri_validate_nqonl_line(const uint8_t* line, size_t len);
extern int nanaa_noqeri_validate_nqsvbe(const uint8_t* buf, size_t len);
extern int nanaa_noqeri_validate_nqonle(const uint8_t* buf, size_t len);

/* --- SHA-256 --- */
static void sha256_hex(const uint8_t* data, size_t len, char out_hex[65]) {
    static const uint32_t k[64] = {
        0x428a2f98U,0x71374491U,0xb5c0fbcfU,0xe9b5dba5U,0x3956c25bU,0x59f111f1U,0x923f82a4U,0xab1c5ed5U,
        0xd807aa98U,0x12835b01U,0x243185beU,0x550c7dc3U,0x72be5d74U,0x80deb1feU,0x9bdc06a7U,0xc19bf174U,
        0xe49b69c1U,0xefbe4786U,0x0fc19dc6U,0x240ca1ccU,0x2de92c6fU,0x4a7484aaU,0x5cb0a9dcU,0x76f988daU,
        0x983e5152U,0xa831c66dU,0xb00327c8U,0xbf597fc7U,0xc6e00bf3U,0xd5a79147U,0x06ca6351U,0x14292967U,
        0x27b70a85U,0x2e1b2138U,0x4d2c6dfcU,0x53380d13U,0x650a7354U,0x766a0abbU,0x81c2c92eU,0x92722c85U,
        0xa2bfe8a1U,0xa81a664bU,0xc24b8b70U,0xc76c51a3U,0xd192e819U,0xd6990624U,0xf40e3585U,0x106aa070U,
        0x19a4c116U,0x1e376c08U,0x2748774cU,0x34b0bcb5U,0x391c0cb3U,0x4ed8aa4aU,0x5b9cca4fU,0x682e6ff3U,
        0x748f82eeU,0x78a5636fU,0x84c87814U,0x8cc70208U,0x90befffaU,0xa4506cebU,0xbef9a3f7U,0xc67178f2U
    };
    uint32_t st[8] = {
        0x6a09e667U,0xbb67ae85U,0x3c6ef372U,0xa54ff53aU,
        0x510e527fU,0x9b05688cU,0x1f83d9abU,0x5be0cd19U
    };
    uint8_t buf[64];
    size_t bl = 0;
    uint64_t bitlen = 0;
    #define ROTR(x,n) (((x) >> (n)) | ((x) << (32 - (n))))
    #define XFORM() do { \
        uint32_t m[64]; \
        for (int _i = 0; _i < 16; ++_i) \
            m[_i] = ((uint32_t)buf[_i*4]<<24)|((uint32_t)buf[_i*4+1]<<16)|((uint32_t)buf[_i*4+2]<<8)|buf[_i*4+3]; \
        for (int _i = 16; _i < 64; ++_i) { \
            uint32_t s0 = ROTR(m[_i-15],7)^ROTR(m[_i-15],18)^(m[_i-15]>>3); \
            uint32_t s1 = ROTR(m[_i-2],17)^ROTR(m[_i-2],19)^(m[_i-2]>>10); \
            m[_i] = m[_i-16]+s0+m[_i-7]+s1; \
        } \
        uint32_t a=st[0],b=st[1],c=st[2],d=st[3],e=st[4],f=st[5],g=st[6],h=st[7]; \
        for (int _i = 0; _i < 64; ++_i) { \
            uint32_t S1=ROTR(e,6)^ROTR(e,11)^ROTR(e,25), ch=(e&f)^((~e)&g), t1=h+S1+ch+k[_i]+m[_i]; \
            uint32_t S0=ROTR(a,2)^ROTR(a,13)^ROTR(a,22), maj=(a&b)^(a&c)^(b&c), t2=S0+maj; \
            h=g; g=f; f=e; e=d+t1; d=c; c=b; b=a; a=t1+t2; \
        } \
        st[0]+=a; st[1]+=b; st[2]+=c; st[3]+=d; st[4]+=e; st[5]+=f; st[6]+=g; st[7]+=h; \
    } while(0)

    for (size_t i = 0; i < len; ++i) {
        buf[bl++] = data[i];
        if (bl == 64) { XFORM(); bitlen += 512; bl = 0; }
    }
    size_t i = bl;
    if (bl < 56) { buf[i++] = 0x80; while (i < 56) buf[i++] = 0; }
    else { buf[i++] = 0x80; while (i < 64) buf[i++] = 0; XFORM(); memset(buf, 0, 56); }
    bitlen += (uint64_t)bl * 8ULL;
    for (int j = 0; j < 8; ++j) buf[63 - j] = (uint8_t)((bitlen >> (j * 8)) & 0xffU);
    XFORM();
    #undef ROTR
    #undef XFORM
    for (int j = 0; j < 8; ++j) snprintf(out_hex + j * 8, 9, "%08x", st[j]);
    out_hex[64] = '\0';
}

/* --- File I/O --- */
static uint8_t* read_all(const char* path, size_t* out_len) {
    FILE* f = fopen(path, "rb");
    if (!f) return NULL;
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return NULL; }
    long sz = ftell(f);
    if (sz < 0) { fclose(f); return NULL; }
    rewind(f);
    uint8_t* buf = (uint8_t*)malloc((size_t)sz + 1);
    if (!buf) { fclose(f); return NULL; }
    if (sz > 0 && fread(buf, 1, (size_t)sz, f) != (size_t)sz) { free(buf); fclose(f); return NULL; }
    buf[sz] = '\0';
    fclose(f);
    *out_len = (size_t)sz;
    return buf;
}

static int write_all(const char* path, const uint8_t* data, size_t len) {
    FILE* f = fopen(path, "wb");
    if (!f) return -1;
    if (len > 0 && fwrite(data, 1, len, f) != len) { fclose(f); return -1; }
    fclose(f);
    return 0;
}

static void mkdir_p(const char* dir) {
    char tmp[1024];
    snprintf(tmp, sizeof(tmp), "%s", dir);
    for (char* p = tmp + 1; *p; ++p) {
        if (*p == '/') { *p = '\0'; mkdir(tmp, 0755); *p = '/'; }
    }
    mkdir(tmp, 0755);
}

static inline uint16_t rd16(const uint8_t* p) { return (uint16_t)p[0] | ((uint16_t)p[1] << 8); }
static inline uint32_t rd32(const uint8_t* p) { return (uint32_t)p[0] | ((uint32_t)p[1]<<8) | ((uint32_t)p[2]<<16) | ((uint32_t)p[3]<<24); }
static inline uint64_t rd64(const uint8_t* p) { uint64_t v=0; for(int i=0;i<8;++i) v|=(uint64_t)p[i]<<(i*8); return v; }
static inline void wr16(uint8_t* p, uint16_t v) { p[0]=(uint8_t)v; p[1]=(uint8_t)(v>>8); }
static inline void wr32(uint8_t* p, uint32_t v) { p[0]=(uint8_t)v; p[1]=(uint8_t)(v>>8); p[2]=(uint8_t)(v>>16); p[3]=(uint8_t)(v>>24); }
static inline void wr64(uint8_t* p, uint64_t v) { for(int i=0;i<8;++i) p[i]=(uint8_t)(v>>(i*8)); }

/* --- Minimal NQON / NQONL Value AST --- */
typedef enum { NQ_NULL, NQ_BOOL, NQ_INT, NQ_DOUBLE, NQ_STR, NQ_ARR, NQ_OBJ } NqKind;
typedef struct NqVal NqVal;
struct NqVal {
    NqKind kind;
    int bval;
    int64_t ival;
    double dval;
    char* sval;
    NqVal* arr; size_t arr_len, arr_cap;
    char** keys; NqVal* vals; size_t obj_len, obj_cap;
};

static NqVal nq_make(NqKind k) { NqVal v; memset(&v, 0, sizeof(v)); v.kind = k; return v; }
static char* cstrdup(const char* s) { size_t n = strlen(s); char* r = (char*)malloc(n+1); if(r) memcpy(r,s,n+1); return r; }
static void nq_free(NqVal* v) {
    if (!v) return;
    free(v->sval);
    for (size_t i = 0; i < v->arr_len; ++i) nq_free(&v->arr[i]);
    free(v->arr);
    for (size_t i = 0; i < v->obj_len; ++i) { free(v->keys[i]); nq_free(&v->vals[i]); }
    free(v->keys); free(v->vals);
    memset(v, 0, sizeof(*v));
}

static NqVal nq_clone(const NqVal* src) {
    NqVal v = nq_make(src->kind);
    v.bval = src->bval; v.ival = src->ival; v.dval = src->dval;
    if (src->sval) v.sval = cstrdup(src->sval);
    if (src->arr_len) {
        v.arr = (NqVal*)calloc(src->arr_len, sizeof(NqVal));
        v.arr_len = v.arr_cap = src->arr_len;
        for (size_t i = 0; i < src->arr_len; ++i) v.arr[i] = nq_clone(&src->arr[i]);
    }
    if (src->obj_len) {
        v.keys = (char**)calloc(src->obj_len, sizeof(char*));
        v.vals = (NqVal*)calloc(src->obj_len, sizeof(NqVal));
        v.obj_len = v.obj_cap = src->obj_len;
        for (size_t i = 0; i < src->obj_len; ++i) {
            v.keys[i] = cstrdup(src->keys[i]);
            v.vals[i] = nq_clone(&src->vals[i]);
        }
    }
    return v;
}

static const NqVal* nq_get(const NqVal* o, const char* key) {
    if (!o || o->kind != NQ_OBJ) return NULL;
    for (size_t i = 0; i < o->obj_len; ++i) if (strcmp(o->keys[i], key) == 0) return &o->vals[i];
    return NULL;
}

static void nq_set(NqVal* o, const char* key, NqVal val) {
    o->kind = NQ_OBJ;
    for (size_t i = 0; i < o->obj_len; ++i) {
        if (strcmp(o->keys[i], key) == 0) { nq_free(&o->vals[i]); o->vals[i] = val; return; }
    }
    if (o->obj_len == o->obj_cap) {
        o->obj_cap = o->obj_cap ? o->obj_cap * 2 : 8;
        o->keys = (char**)realloc(o->keys, o->obj_cap * sizeof(char*));
        o->vals = (NqVal*)realloc(o->vals, o->obj_cap * sizeof(NqVal));
    }
    o->keys[o->obj_len] = cstrdup(key);
    o->vals[o->obj_len] = val;
    o->obj_len++;
}

static void nq_push(NqVal* a, NqVal val) {
    a->kind = NQ_ARR;
    if (a->arr_len == a->arr_cap) {
        a->arr_cap = a->arr_cap ? a->arr_cap * 2 : 8;
        a->arr = (NqVal*)realloc(a->arr, a->arr_cap * sizeof(NqVal));
    }
    a->arr[a->arr_len++] = val;
}

/* --- NQON / NQONL Parser --- */
typedef struct { const char* s; size_t i, n; int allow_comments; } PState;
static void p_skip(PState* p) {
    for (;;) {
        while (p->i < p->n && isspace((unsigned char)p->s[p->i])) p->i++;
        if (p->allow_comments && p->i + 1 < p->n && p->s[p->i] == '/' && p->s[p->i+1] == '/') {
            p->i += 2; while (p->i < p->n && p->s[p->i] != '\n') p->i++; continue;
        }
        if (p->allow_comments && p->i + 1 < p->n && p->s[p->i] == '/' && p->s[p->i+1] == '*') {
            p->i += 2; while (p->i + 1 < p->n && !(p->s[p->i] == '*' && p->s[p->i+1] == '/')) p->i++;
            if (p->i + 1 < p->n) p->i += 2; continue;
        }
        break;
    }
}

static int p_val(PState* p, int depth, NqVal* out);

static char* p_str(PState* p) {
    if (p->i >= p->n || p->s[p->i] != '"') return NULL;
    p->i++;
    size_t cap = 64, len = 0;
    char* buf = (char*)malloc(cap);
    while (p->i < p->n) {
        char c = p->s[p->i++];
        if (c == '"') { buf[len] = '\0'; return buf; }
        if (c == '\\' && p->i < p->n) {
            char e = p->s[p->i++];
            switch (e) {
                case '"': c = '"'; break; case '\\': c = '\\'; break; case '/': c = '/'; break;
                case 'b': c = '\b'; break; case 'f': c = '\f'; break; case 'n': c = '\n'; break;
                case 'r': c = '\r'; break; case 't': c = '\t'; break;
                default: c = e; break;
            }
        }
        if (len + 2 >= cap) { cap *= 2; buf = (char*)realloc(buf, cap); }
        buf[len++] = c;
    }
    free(buf);
    return NULL;
}

static char* p_key(PState* p) {
    p_skip(p);
    if (p->i < p->n && p->s[p->i] == '"') return p_str(p);
    if (p->i >= p->n || !(isalpha((unsigned char)p->s[p->i]) || p->s[p->i] == '_')) return NULL;
    size_t s = p->i++;
    while (p->i < p->n && (isalnum((unsigned char)p->s[p->i]) || p->s[p->i] == '_' || p->s[p->i] == '-')) p->i++;
    size_t len = p->i - s;
    char* r = (char*)malloc(len + 1);
    memcpy(r, p->s + s, len); r[len] = '\0';
    return r;
}

static int p_obj(PState* p, int braced, int depth, NqVal* out) {
    if (depth >= 32) return -1;
    if (braced) { if (p->i >= p->n || p->s[p->i] != '{') return -1; p->i++; }
    *out = nq_make(NQ_OBJ);
    for (;;) {
        p_skip(p);
        if (braced && p->i < p->n && p->s[p->i] == '}') { p->i++; return 0; }
        if (p->i >= p->n) return braced ? -1 : 0;
        char* k = p_key(p);
        if (!k) { nq_free(out); return -1; }
        p_skip(p);
        NqVal v = nq_make(NQ_NULL);
        if (p->i < p->n && p->s[p->i] == '=') { p->i++; if (p_val(p, depth + 1, &v) != 0) { free(k); nq_free(out); return -1; } }
        else if (p->i < p->n && p->s[p->i] == '{') { if (p_obj(p, 1, depth + 1, &v) != 0) { free(k); nq_free(out); return -1; } }
        else { free(k); nq_free(out); return -1; }
        nq_set(out, k, v);
        free(k);
        p_skip(p);
        if (p->i < p->n && p->s[p->i] == ',') p->i++;
    }
}

static int p_val(PState* p, int depth, NqVal* out) {
    p_skip(p);
    if (p->i >= p->n) return -1;
    char c = p->s[p->i];
    if (c == '"') { char* s = p_str(p); if (!s) return -1; *out = nq_make(NQ_STR); out->sval = s; return 0; }
    if (c == '{') return p_obj(p, 1, depth, out);
    if (c == '[') {
        if (depth >= 32) return -1;
        p->i++; *out = nq_make(NQ_ARR);
        for (;;) {
            p_skip(p);
            if (p->i < p->n && p->s[p->i] == ']') { p->i++; return 0; }
            if (p->i >= p->n) { nq_free(out); return -1; }
            NqVal elem;
            if (p_val(p, depth + 1, &elem) != 0) { nq_free(out); return -1; }
            nq_push(out, elem);
            p_skip(p);
            if (p->i < p->n && p->s[p->i] == ',') p->i++;
        }
    }
    size_t s = p->i;
    while (p->i < p->n) {
        char ch = p->s[p->i];
        if (isspace((unsigned char)ch) || ch==',' || ch==']' || ch=='=' || ch=='}' || ch=='{' || ch=='[') break;
        p->i++;
    }
    if (p->i == s) return -1;
    size_t len = p->i - s;
    char* tok = (char*)malloc(len + 1);
    memcpy(tok, p->s + s, len); tok[len] = '\0';
    if (strcmp(tok, "true") == 0) { *out = nq_make(NQ_BOOL); out->bval = 1; free(tok); return 0; }
    if (strcmp(tok, "false") == 0) { *out = nq_make(NQ_BOOL); out->bval = 0; free(tok); return 0; }
    if (strcmp(tok, "null") == 0) { *out = nq_make(NQ_NULL); free(tok); return 0; }
    char* endp = NULL;
    if (strchr(tok, '.') == NULL && strchr(tok, 'e') == NULL && strchr(tok, 'E') == NULL) {
        long long iv = strtoll(tok, &endp, 10);
        if (endp && *endp == '\0' && (isdigit((unsigned char)tok[0]) || (tok[0]=='-' && isdigit((unsigned char)tok[1])))) {
            *out = nq_make(NQ_INT); out->ival = (int64_t)iv; out->dval = (double)iv; free(tok); return 0;
        }
    }
    endp = NULL;
    double dv = strtod(tok, &endp);
    if (endp && *endp == '\0' && isfinite(dv) && (isdigit((unsigned char)tok[0]) || (tok[0]=='-' && isdigit((unsigned char)tok[1])))) {
        *out = nq_make(NQ_DOUBLE); out->dval = dv; free(tok); return 0;
    }
    *out = nq_make(NQ_STR); out->sval = tok; return 0;
}

static int parse_nqon_c(const char* text, size_t len, NqVal* out) {
    PState p = {text, 0, len, 1};
    p_skip(&p);
    int rc = (p.i < p.n && p.s[p.i] == '{') ? p_obj(&p, 1, 0, out) : p_obj(&p, 0, 0, out);
    if (rc != 0) return -1;
    p_skip(&p);
    return (p.i == p.n) ? 0 : -1;
}

static int parse_nqonl_c(const char* line, size_t len, NqVal* out) {
    if (nanaa_noqeri_validate_nqonl_line((const uint8_t*)line, len) != 0) return -1;
    PState p = {line, 0, len, 0};
    p_skip(&p);
    size_t save = p.i;
    char* k = p_key(&p);
    int implicit = 0;
    if (k) { p_skip(&p); if (p.i < p.n && (p.s[p.i] == '=' || p.s[p.i] == '{')) implicit = 1; free(k); }
    p.i = save;
    int rc = implicit ? p_obj(&p, 0, 0, out) : p_val(&p, 0, out);
    if (rc != 0) return -1;
    p_skip(&p);
    return (p.i == p.n) ? 0 : -1;
}

/* --- Dynamic String Builder for NQONL/NQON Serialization --- */
typedef struct { char* data; size_t len, cap; } SBuf;
static void sb_add(SBuf* s, const char* txt, size_t n) {
    if (s->len + n + 1 >= s->cap) {
        while (s->len + n + 1 >= s->cap) s->cap = s->cap ? s->cap * 2 : 256;
        s->data = (char*)realloc(s->data, s->cap);
    }
    memcpy(s->data + s->len, txt, n); s->len += n; s->data[s->len] = '\0';
}
static void sb_cstr(SBuf* s, const char* txt) { sb_add(s, txt, strlen(txt)); }

static int can_omit_q(const char* s) {
    if (!s || !*s || strcmp(s,"true")==0 || strcmp(s,"false")==0 || strcmp(s,"null")==0) return 0;
    if (isdigit((unsigned char)s[0]) || (s[0]=='-' && isdigit((unsigned char)s[1]))) {
        char* ep=NULL; strtod(s, &ep); if (ep && *ep=='\0') return 0;
    }
    for (const char* p=s; *p; ++p) {
        char c=*p;
        if (!(isalnum((unsigned char)c)||c=='_'||c=='.'||c=='/'||c=='@'||c==':'||c=='+'||c=='-')) return 0;
    }
    return 1;
}

static void sb_qstr(SBuf* sb, const char* s) {
    sb_cstr(sb, "\"");
    for (const unsigned char* p=(const unsigned char*)s; *p; ++p) {
        if (*p=='"') sb_cstr(sb, "\\\"");
        else if (*p=='\\') sb_cstr(sb, "\\\\");
        else if (*p=='\n') sb_cstr(sb, "\\n");
        else if (*p=='\r') sb_cstr(sb, "\\r");
        else if (*p=='\t') sb_cstr(sb, "\\t");
        else { char ch=(char)*p; sb_add(sb, &ch, 1); }
    }
    sb_cstr(sb, "\"");
}

static void sb_nqval(SBuf* sb, const NqVal* v, int depth) {
    char tmp[64];
    switch (v->kind) {
        case NQ_NULL: sb_cstr(sb, "null"); break;
        case NQ_BOOL: sb_cstr(sb, v->bval ? "true" : "false"); break;
        case NQ_INT: snprintf(tmp, sizeof(tmp), "%lld", (long long)v->ival); sb_cstr(sb, tmp); break;
        case NQ_DOUBLE:
            if (v->dval == 0.0) sb_cstr(sb, "0");
            else { snprintf(tmp, sizeof(tmp), "%.17g", v->dval); sb_cstr(sb, tmp); }
            break;
        case NQ_STR: if (can_omit_q(v->sval)) sb_cstr(sb, v->sval); else sb_qstr(sb, v->sval); break;
        case NQ_ARR:
            sb_cstr(sb, "[");
            for (size_t i=0; i<v->arr_len; ++i) { if (i) sb_cstr(sb, " "); sb_nqval(sb, &v->arr[i], depth+1); }
            sb_cstr(sb, "]");
            break;
        case NQ_OBJ: {
            if (depth > 0) sb_cstr(sb, "{");
            for (size_t i=0; i<v->obj_len; ++i) {
                if (i) sb_cstr(sb, " ");
                sb_cstr(sb, v->keys[i]);
                if (v->vals[i].kind == NQ_OBJ) sb_nqval(sb, &v->vals[i], depth+1);
                else { sb_cstr(sb, "="); sb_nqval(sb, &v->vals[i], depth+1); }
            }
            if (depth > 0) sb_cstr(sb, "}");
            break;
        }
    }
}

/* --- Unpack Helper for f32/f16/bf16/i8/i4/b158/t5 --- */
static size_t dtype_bytes(const char* dt, size_t cnt) {
    if (strcmp(dt, "f32") == 0) return cnt * 4;
    if (strcmp(dt, "f16") == 0 || strcmp(dt, "bf16") == 0) return cnt * 2;
    if (strcmp(dt, "i8") == 0) return cnt;
    if (strcmp(dt, "i4") == 0) return (cnt + 1) / 2;
    if (strcmp(dt, "b158") == 0) return (cnt + 3) / 4;
    if (strcmp(dt, "t5") == 0) return (cnt + 4) / 5;
    return 0;
}

static float f16_bits_to_f32(uint16_t h) {
    uint32_t s = (h & 0x8000U) ? 1U : 0U;
    uint32_t e = (h >> 10) & 0x1fU;
    uint32_t m = h & 0x3ffU;
    float val = (e == 0) ? ldexpf((float)m, -24)
              : (e == 31) ? (m ? NAN : INFINITY)
                          : ldexpf((float)(1024 + m), (int)e - 25);
    return s ? -val : val;
}

static int unpack_f32(const uint8_t* b, size_t len, const char* dt, size_t cnt, double sc, int has_sc, float* out) {
    if (len != dtype_bytes(dt, cnt)) return -1;
    int scaled = (strcmp(dt,"i8")==0 || strcmp(dt,"i4")==0 || strcmp(dt,"b158")==0 || strcmp(dt,"t5")==0);
    if (scaled && (!has_sc || !isfinite(sc) || sc <= 0.0)) return -1;
    if (strcmp(dt, "f32") == 0) {
        for (size_t i=0; i<cnt; ++i) { uint32_t u=rd32(b+i*4); memcpy(&out[i], &u, 4); if (!isfinite(out[i])) return -1; }
    } else if (strcmp(dt, "f16") == 0) {
        for (size_t i=0; i<cnt; ++i) { out[i] = f16_bits_to_f32(rd16(b+i*2)); if (!isfinite(out[i])) return -1; }
    } else if (strcmp(dt, "bf16") == 0) {
        for (size_t i=0; i<cnt; ++i) { uint32_t u=(uint32_t)rd16(b+i*2)<<16; memcpy(&out[i], &u, 4); if (!isfinite(out[i])) return -1; }
    } else if (strcmp(dt, "i8") == 0) {
        for (size_t i=0; i<cnt; ++i) { int8_t q=(int8_t)b[i]; if (q==-128) return -1; out[i]=(float)((double)q*sc); }
    } else if (strcmp(dt, "i4") == 0) {
        for (size_t i=0; i<cnt; ++i) {
            uint8_t nib=(b[i>>1]>>((i&1)*4))&15; if (nib==8) return -1;
            int8_t q=(nib>=8)?(int8_t)nib-16:(int8_t)nib; out[i]=(float)((double)q*sc);
        }
    } else if (strcmp(dt, "b158") == 0) {
        return (nanaa_dequantize_b158(b, len, cnt, sc, out, cnt) == NANAA_OK) ? 0 : -1;
    } else if (strcmp(dt, "t5") == 0) {
        return (nanaa_dequantize_t5(b, len, cnt, sc, out, cnt) == NANAA_OK) ? 0 : -1;
    } else return -1;
    return 0;
}

static size_t shape_cnt(const NqVal* sh) {
    if (!sh || sh->kind != NQ_ARR) return 0;
    size_t n = 1;
    for (size_t i=0; i<sh->arr_len; ++i) n *= (size_t)sh->arr[i].ival;
    return n;
}

static int parse_nqnx_meta(const uint8_t* raw, size_t raw_len, uint32_t* out_schema,
                           const uint8_t** out_w, size_t* out_wlen, NqVal* out_meta) {
    if (nanaa_noqeri_validate_nqnx_header(raw, raw_len) != 0) return -1;
    uint32_t schema = rd32(raw + 16);
    uint32_t sec_cnt = rd32(raw + 20);
    const uint8_t* meta_p = NULL; size_t meta_l = 0;
    *out_w = NULL; *out_wlen = 0;
    for (uint32_t i=0; i<sec_cnt; ++i) {
        const uint8_t* e = raw + 64 + i * 32;
        uint16_t k = rd16(e); uint64_t off = rd64(e + 8); uint64_t sz = rd64(e + 16);
        if (k == 0x100) { meta_p = raw + off; meta_l = (size_t)sz; }
        if (k == 0x101) { *out_w = raw + off; *out_wlen = (size_t)sz; }
    }
    if (!meta_p || !*out_w) return -1;
    *out_schema = schema;
    if (schema == 0x4e514c32U || schema == 0x4e514c33U) {
        *out_meta = nq_make(NQ_OBJ);
        NqVal ins = nq_make(NQ_ARR), inits = nq_make(NQ_ARR), nodes = nq_make(NQ_ARR), outs = nq_make(NQ_ARR);
        const char* cur = (const char*)meta_p; const char* end = cur + meta_l;
        int got_hdr = 0;
        while (cur < end) {
            const char* nl = (const char*)memchr(cur, '\n', (size_t)(end - cur));
            size_t ll = nl ? (size_t)(nl - cur) : (size_t)(end - cur);
            if (ll > 0) {
                NqVal r;
                if (parse_nqonl_c(cur, ll, &r) != 0) { nq_free(&ins); nq_free(&inits); nq_free(&nodes); nq_free(&outs); return -1; }
                const NqVal* rec = nq_get(&r, "record");
                if (!rec || rec->kind != NQ_STR) { nq_free(&r); return -1; }
                if (!got_hdr) {
                    if (strcmp(rec->sval, "graph") != 0) { nq_free(&r); return -1; }
                    nq_set(out_meta, "schema", nq_clone(nq_get(&r, "schema")));
                    nq_set(out_meta, "opset", nq_clone(nq_get(&r, "opset")));
                    got_hdr = 1;
                } else {
                    const NqVal* v = nq_get(&r, "value");
                    if (!v) { nq_free(&r); return -1; }
                    if (strcmp(rec->sval, "input")==0) nq_push(&ins, nq_clone(v));
                    else if (strcmp(rec->sval, "initializer")==0) nq_push(&inits, nq_clone(v));
                    else if (strcmp(rec->sval, "node")==0) nq_push(&nodes, nq_clone(v));
                    else if (strcmp(rec->sval, "output")==0) nq_push(&outs, nq_clone(v));
                }
                nq_free(&r);
            }
            cur = nl ? nl + 1 : end;
        }
        nq_set(out_meta, "inputs", ins); nq_set(out_meta, "initializers", inits);
        nq_set(out_meta, "nodes", nodes); nq_set(out_meta, "outputs", outs);
        return got_hdr ? 0 : -1;
    }
    return parse_nqon_c((const char*)meta_p, meta_l, out_meta);
}

intptr_t nanaa_compress_nqnx_file(const char* input_path, const char* output_path) {
    if (!input_path || !output_path) return NANAA_ERR_INVALID;
    size_t raw_len = 0; uint8_t* raw = read_all(input_path, &raw_len);
    if (!raw) return NANAA_ERR_IO;
    uint32_t schema = 0; const uint8_t* wsec = NULL; size_t wsec_len = 0; NqVal meta = nq_make(NQ_NULL);
    if (parse_nqnx_meta(raw, raw_len, &schema, &wsec, &wsec_len, &meta) != 0) {
        free(raw); nq_free(&meta); return NANAA_ERR_FORMAT;
    }

    NqVal* inits = NULL;
    for (size_t i=0; i<meta.obj_len; ++i) if (strcmp(meta.keys[i], "initializers")==0) inits = &meta.vals[i];
    if (!inits || inits->kind != NQ_ARR) { free(raw); nq_free(&meta); return NANAA_ERR_FORMAT; }

    NqVal s_str = nq_make(NQ_STR); s_str.sval = cstrdup("nqnx-model-2"); nq_set(&meta, "schema", s_str);
    NqVal o_int = nq_make(NQ_INT); o_int.ival = 2; o_int.dval = 2.0; nq_set(&meta, "opset", o_int);

    uint8_t* new_w = NULL; size_t new_w_len = 0, new_w_cap = 0;
    for (size_t i=0; i<inits->arr_len; ++i) {
        NqVal* init = &inits->arr[i];
        const char* dt = nq_get(init, "dtype")->sval;
        size_t cnt = shape_cnt(nq_get(init, "shape"));
        size_t off = (size_t)nq_get(init, "offset")->ival;
        size_t len = (size_t)nq_get(init, "length")->ival;
        const NqVal* scv = nq_get(init, "scale");
        if (off + len > wsec_len) { free(new_w); free(raw); nq_free(&meta); return NANAA_ERR_FORMAT; }

        float* f32 = (float*)malloc(cnt * sizeof(float));
        if (unpack_f32(wsec + off, len, dt, cnt, scv ? scv->dval : 0.0, scv != NULL, f32) != 0) {
            free(f32); free(new_w); free(raw); nq_free(&meta); return NANAA_ERR_FORMAT;
        }
        size_t p_len = nanaa_t5_storage_bytes(cnt);
        size_t aligned_off = (new_w_len + 63) & ~(size_t)63;
        if (aligned_off + p_len > new_w_cap) {
            new_w_cap = (aligned_off + p_len) * 2 + 64;
            new_w = (uint8_t*)realloc(new_w, new_w_cap);
        }
        if (aligned_off > new_w_len) memset(new_w + new_w_len, 0, aligned_off - new_w_len);
        double scale = 1.0;
        if (nanaa_quantize_t5(f32, cnt, new_w + aligned_off, p_len, &scale) != NANAA_OK) {
            free(f32); free(new_w); free(raw); nq_free(&meta); return NANAA_ERR_NONFINITE;
        }
        free(f32);
        new_w_len = aligned_off + p_len;

        NqVal dt_v = nq_make(NQ_STR); dt_v.sval = cstrdup("t5"); nq_set(init, "dtype", dt_v);
        NqVal off_v = nq_make(NQ_INT); off_v.ival = (int64_t)aligned_off; nq_set(init, "offset", off_v);
        NqVal len_v = nq_make(NQ_INT); len_v.ival = (int64_t)p_len; nq_set(init, "length", len_v);
        NqVal sc_v = nq_make(NQ_DOUBLE); sc_v.dval = scale; nq_set(init, "scale", sc_v);
    }

    SBuf sb = {0};
    NqVal h = nq_make(NQ_OBJ);
    NqVal r_g = nq_make(NQ_STR); r_g.sval = cstrdup("graph"); nq_set(&h, "record", r_g);
    nq_set(&h, "schema", nq_clone(nq_get(&meta, "schema")));
    nq_set(&h, "opset", nq_clone(nq_get(&meta, "opset")));
    sb_nqval(&sb, &h, 0); sb_cstr(&sb, "\n"); nq_free(&h);

    const char* fields[4] = {"inputs", "initializers", "nodes", "outputs"};
    const char* rnames[4] = {"input", "initializer", "node", "output"};
    for (int f=0; f<4; ++f) {
        const NqVal* arr = nq_get(&meta, fields[f]);
        if (!arr) continue;
        for (size_t i=0; i<arr->arr_len; ++i) {
            NqVal r = nq_make(NQ_OBJ);
            NqVal rn = nq_make(NQ_STR); rn.sval = cstrdup(rnames[f]); nq_set(&r, "record", rn);
            nq_set(&r, "value", nq_clone(&arr->arr[i]));
            sb_nqval(&sb, &r, 0); sb_cstr(&sb, "\n"); nq_free(&r);
        }
    }

    uint64_t pay_off = 128; /* 64 hdr + 2*32 dir = 128 (already 8-byte aligned) */
    uint64_t m_off = pay_off;
    uint64_t w_off = (m_off + sb.len + 63) & ~(uint64_t)63;
    uint64_t total = w_off + new_w_len;
    uint8_t* out = (uint8_t*)calloc(1, (size_t)total);
    memcpy(out, "NQNX", 4);
    wr16(out+4, 1); wr16(out+6, 64); wr32(out+8, 0); wr16(out+12, 0x100); wr16(out+14, 1);
    wr32(out+16, 0x4e514c33U); wr32(out+20, 2);
    wr64(out+24, 64); wr64(out+32, 64); wr64(out+40, pay_off); wr64(out+48, total - pay_off);
    wr16(out+64, 0x100); wr16(out+66, 0); wr32(out+68, 8); wr64(out+72, m_off); wr64(out+80, sb.len); wr64(out+88, sb.len);
    wr16(out+96, 0x101); wr16(out+98, 0); wr32(out+100, 64); wr64(out+104, w_off); wr64(out+112, new_w_len); wr64(out+120, new_w_len);
    memcpy(out + m_off, sb.data, sb.len);
    if (new_w_len) memcpy(out + w_off, new_w, new_w_len);
    wr64(out+56, nanaa_noqeri_fnv1a_64(out + pay_off, (size_t)(total - pay_off)));

    int wrc = write_all(output_path, out, (size_t)total);
    free(out); free(sb.data); free(new_w); free(raw); nq_free(&meta);
    return (wrc == 0) ? NANAA_OK : NANAA_ERR_IO;
}

intptr_t nanaa_compress_external_dir(const char* input_dir, const char* output_dir, int keep_norms_f32) {
    if (!input_dir || !output_dir) return NANAA_ERR_INVALID;
    char pbuf[1024]; snprintf(pbuf, sizeof(pbuf), "%s/model.nqonl", input_dir);
    size_t mlen = 0; uint8_t* mraw = read_all(pbuf, &mlen);
    NqVal cfg = nq_make(NQ_NULL), tdescs = nq_make(NQ_ARR);
    if (mraw) {
        const char* cur = (const char*)mraw; const char* end = cur + mlen; int got_hdr = 0;
        while (cur < end) {
            const char* nl = (const char*)memchr(cur, '\n', (size_t)(end - cur));
            size_t ll = nl ? (size_t)(nl - cur) : (size_t)(end - cur);
            if (ll > 0) {
                NqVal r;
                if (parse_nqonl_c(cur, ll, &r) != 0) { free(mraw); nq_free(&cfg); nq_free(&tdescs); return NANAA_ERR_FORMAT; }
                const NqVal* rec = nq_get(&r, "record");
                if (!got_hdr && rec && strcmp(rec->sval, "model")==0) { cfg = nq_clone(nq_get(&r, "config")); got_hdr = 1; }
                else if (got_hdr && rec && strcmp(rec->sval, "tensor")==0) { nq_push(&tdescs, nq_clone(nq_get(&r, "value"))); }
                nq_free(&r);
            }
            cur = nl ? nl + 1 : end;
        }
        free(mraw);
        if (!got_hdr) { nq_free(&cfg); nq_free(&tdescs); return NANAA_ERR_FORMAT; }
    } else {
        snprintf(pbuf, sizeof(pbuf), "%s/model.nqon", input_dir);
        mraw = read_all(pbuf, &mlen);
        if (!mraw) return NANAA_ERR_IO;
        NqVal m;
        if (parse_nqon_c((const char*)mraw, mlen, &m) != 0) { free(mraw); return NANAA_ERR_FORMAT; }
        free(mraw);
        cfg = nq_clone(nq_get(&m, "config"));
        tdescs = nq_clone(nq_get(&m, "tensors"));
        nq_free(&m);
    }

    mkdir_p(output_dir);
    SBuf sb = {0};
    NqVal hdr = nq_make(NQ_OBJ);
    NqVal rm = nq_make(NQ_STR); rm.sval = cstrdup("model"); nq_set(&hdr, "record", rm);
    NqVal sc = nq_make(NQ_STR); sc.sval = cstrdup("nqnx-external-transformer-lines-2"); nq_set(&hdr, "schema", sc);
    nq_set(&hdr, "config", nq_clone(&cfg));
    sb_nqval(&sb, &hdr, 0); sb_cstr(&sb, "\n"); nq_free(&hdr);

    for (size_t i = 0; i < tdescs.arr_len; ++i) {
        const NqVal* td = &tdescs.arr[i];
        const char* name = nq_get(td, "name")->sval;
        const NqVal* shape = nq_get(td, "shape");
        const char* dtype = nq_get(td, "dtype")->sval;
        const char* file = nq_get(td, "file")->sval;
        const char* sha = nq_get(td, "sha256")->sval;
        const NqVal* scv = nq_get(td, "scale");

        char wpath[1024]; snprintf(wpath, sizeof(wpath), "%s/%s", input_dir, file);
        size_t wlen = 0; uint8_t* wraw = read_all(wpath, &wlen);
        if (!wraw) { free(sb.data); nq_free(&cfg); nq_free(&tdescs); return NANAA_ERR_IO; }
        char hbuf[65]; sha256_hex(wraw, wlen, hbuf);
        if (strcmp(hbuf, sha) != 0) { free(wraw); free(sb.data); nq_free(&cfg); nq_free(&tdescs); return NANAA_ERR_FORMAT; }

        size_t cnt = shape_cnt(shape);
        float* f32 = (float*)malloc(cnt * sizeof(float));
        if (unpack_f32(wraw, wlen, dtype, cnt, scv ? scv->dval : 0.0, scv != NULL, f32) != 0) {
            free(f32); free(wraw); free(sb.data); nq_free(&cfg); nq_free(&tdescs); return NANAA_ERR_FORMAT;
        }
        free(wraw);

        int is_norm = (shape->arr_len == 1);
        const char* ndt = (keep_norms_f32 && is_norm) ? "f32" : "t5";
        size_t out_len = strcmp(ndt, "f32") == 0 ? cnt * 4 : nanaa_t5_storage_bytes(cnt);
        uint8_t* out_w = (uint8_t*)malloc(out_len);
        double new_sc = 1.0;
        if (strcmp(ndt, "f32") == 0) {
            for (size_t j = 0; j < cnt; ++j) { uint32_t u=0; memcpy(&u, &f32[j], 4); wr32(out_w + j * 4, u); }
        } else {
            nanaa_quantize_t5(f32, cnt, out_w, out_len, &new_sc);
        }
        free(f32);

        char fname[32]; snprintf(fname, sizeof(fname), "%08zu.bin", i);
        snprintf(wpath, sizeof(wpath), "%s/%s", output_dir, fname);
        write_all(wpath, out_w, out_len);
        sha256_hex(out_w, out_len, hbuf);
        free(out_w);

        NqVal ntd = nq_make(NQ_OBJ);
        NqVal vn = nq_make(NQ_STR); vn.sval = cstrdup(name); nq_set(&ntd, "name", vn);
        nq_set(&ntd, "shape", nq_clone(shape));
        NqVal vdt = nq_make(NQ_STR); vdt.sval = cstrdup(ndt); nq_set(&ntd, "dtype", vdt);
        NqVal vf = nq_make(NQ_STR); vf.sval = cstrdup(fname); nq_set(&ntd, "file", vf);
        NqVal vb = nq_make(NQ_INT); vb.ival = (int64_t)out_len; nq_set(&ntd, "bytes", vb);
        NqVal vh = nq_make(NQ_STR); vh.sval = cstrdup(hbuf); nq_set(&ntd, "sha256", vh);
        if (strcmp(ndt, "t5") == 0) { NqVal vs = nq_make(NQ_DOUBLE); vs.dval = new_sc; nq_set(&ntd, "scale", vs); }

        NqVal rec = nq_make(NQ_OBJ);
        NqVal rt = nq_make(NQ_STR); rt.sval = cstrdup("tensor"); nq_set(&rec, "record", rt);
        nq_set(&rec, "value", ntd);
        sb_nqval(&sb, &rec, 0); sb_cstr(&sb, "\n"); nq_free(&rec);
    }

    snprintf(pbuf, sizeof(pbuf), "%s/model.nqonl", output_dir);
    int rc = write_all(pbuf, (const uint8_t*)sb.data, sb.len);
    free(sb.data); nq_free(&cfg); nq_free(&tdescs);
    return (rc == 0) ? NANAA_OK : NANAA_ERR_IO;
}

/* --- NQNX G1 Graph Executor --- */
typedef struct {
    char* name; size_t r, c, count; double* data;
    const uint8_t* packed; size_t packed_len; double scale; int packing;
} GSlot;
static GSlot* g_find(GSlot* env, size_t n, const char* name) {
    for (size_t i=0; i<n; ++i) if (strcmp(env[i].name, name)==0) return &env[i];
    return NULL;
}

intptr_t nanaa_run_nqnx_file(
    const char* model_path, const double* input_data, size_t input_len,
    double* output_data, size_t output_capacity, size_t* out_len) {
    if (!model_path || !out_len) return NANAA_ERR_INVALID;
    size_t raw_len = 0; uint8_t* raw = read_all(model_path, &raw_len);
    if (!raw) return NANAA_ERR_IO;
    uint32_t schema = 0; const uint8_t* wsec = NULL; size_t wsec_len = 0; NqVal meta = nq_make(NQ_NULL);
    if (parse_nqnx_meta(raw, raw_len, &schema, &wsec, &wsec_len, &meta) != 0) {
        free(raw); nq_free(&meta); return NANAA_ERR_FORMAT;
    }

    const NqVal* inits = nq_get(&meta, "initializers");
    const NqVal* inputs = nq_get(&meta, "inputs");
    const NqVal* nodes = nq_get(&meta, "nodes");
    const NqVal* outputs = nq_get(&meta, "outputs");
    if (!inits || !inputs || !nodes || !outputs || inputs->arr_len != 1 || outputs->arr_len == 0) {
        free(raw); nq_free(&meta); return NANAA_ERR_FORMAT;
    }

    size_t cap = inits->arr_len + inputs->arr_len + nodes->arr_len + 4;
    GSlot* env = (GSlot*)calloc(cap, sizeof(GSlot));
    size_t env_n = 0;

    for (size_t i=0; i<inits->arr_len; ++i) {
        const NqVal* x = &inits->arr[i];
        const char* dt = nq_get(x, "dtype")->sval;
        const NqVal* sh = nq_get(x, "shape");
        size_t cnt = shape_cnt(sh);
        size_t off = (size_t)nq_get(x, "offset")->ival;
        size_t len = (size_t)nq_get(x, "length")->ival;
        const NqVal* scv = nq_get(x, "scale");
        env[env_n].name = cstrdup(nq_get(x, "name")->sval);
        env[env_n].r = (size_t)sh->arr[0].ival;
        env[env_n].c = (sh->arr_len > 1) ? (size_t)sh->arr[1].ival : 1;
        env[env_n].count = cnt;
        env[env_n].data = NULL;
        env[env_n].packed = NULL;
        env[env_n].packed_len = 0;
        env[env_n].scale = scv ? scv->dval : 1.0;
        env[env_n].packing = 0;
        if (strcmp(dt, "t5") == 0) {
            if (off > wsec_len || len > wsec_len - off ||
                nanaa_validate_t5(wsec + off, len, cnt) != NANAA_OK) {
                for(size_t j=0;j<env_n;++j){free(env[j].name);free(env[j].data);} free(env); free(raw); nq_free(&meta); return NANAA_ERR_FORMAT;
            }
            env[env_n].packed = wsec + off;
            env[env_n].packed_len = len;
            env[env_n].packing = 2;
            env_n++;
            continue;
        }
        float* f32 = (float*)malloc(cnt * sizeof(float));
        if (unpack_f32(wsec + off, len, dt, cnt, scv ? scv->dval : 0.0, scv != NULL, f32) != 0) {
            free(f32); for(size_t j=0;j<env_n;++j){free(env[j].name);free(env[j].data);} free(env); free(raw); nq_free(&meta); return NANAA_ERR_FORMAT;
        }
        double* d = (double*)malloc(cnt * sizeof(double));
        for (size_t j=0; j<cnt; ++j) d[j] = (double)f32[j];
        free(f32);
        env[env_n].data = d;
        env_n++;
    }

    {
        const NqVal* inp = &inputs->arr[0];
        const NqVal* sh = nq_get(inp, "shape");
        size_t cnt = shape_cnt(sh);
        if (cnt != input_len) { for(size_t j=0;j<env_n;++j){free(env[j].name);free(env[j].data);} free(env); free(raw); nq_free(&meta); return NANAA_ERR_INVALID; }
        double* d = (double*)malloc(cnt * sizeof(double));
        memcpy(d, input_data, cnt * sizeof(double));
        env[env_n].name = cstrdup(nq_get(inp, "name")->sval);
        env[env_n].r = (size_t)sh->arr[0].ival;
        env[env_n].c = (sh->arr_len > 1) ? (size_t)sh->arr[1].ival : 1;
        env[env_n].count = cnt; env[env_n].data = d; env_n++;
    }

    for (size_t i=0; i<nodes->arr_len; ++i) {
        const NqVal* nd = &nodes->arr[i];
        const char* op = nq_get(nd, "op")->sval;
        const NqVal* ins = nq_get(nd, "inputs");
        const char* oname = nq_get(nd, "output")->sval;
        GSlot* A = g_find(env, env_n, ins->arr[0].sval);
        GSlot* B = (ins->arr_len > 1) ? g_find(env, env_n, ins->arr[1].sval) : NULL;
        GSlot O = {cstrdup(oname), A->r, A->c, A->count, NULL};
        if (strcmp(op, "MatMul")==0 && B && B->packing == 2) {
            if (!A->data || B->r != A->c) {
                free(O.name); for(size_t j=0;j<env_n;++j){free(env[j].name);free(env[j].data);} free(env); free(raw); nq_free(&meta); return NANAA_ERR_FORMAT;
            }
            O.r = A->r; O.c = B->c; O.count = O.r * O.c;
            O.data = (double*)calloc(O.count, sizeof(double));
            for (size_t r = 0; r < A->r; ++r) {
                for (size_t c = 0; c < B->c; ++c) {
                    double acc = 0.0;
                    for (size_t k = 0; k < B->r; ++k) {
                        size_t wi = k * B->c + c;
                        uint8_t packed = B->packed[wi / 5];
                        for (size_t d = 0; d < wi % 5; ++d) packed = (uint8_t)(packed / 3U);
                        uint8_t digit = (uint8_t)(packed % 3U);
                        if (digit == 2U) acc += A->data[r * A->c + k];
                        else if (digit == 0U) acc -= A->data[r * A->c + k];
                    }
                    O.data[r * O.c + c] = acc * B->scale;
                }
            }
        } else if (strcmp(op, "MatMul")==0 && B) {
            if (!A->data || !B->data) {
                free(O.name); for(size_t j=0;j<env_n;++j){free(env[j].name);free(env[j].data);} free(env); free(raw); nq_free(&meta); return NANAA_ERR_FORMAT;
            }
            O.r = A->r; O.c = B->c; O.count = O.r * O.c;
            O.data = (double*)calloc(O.count, sizeof(double));
            struct NqnxGemm req = {A->data, A->r, A->c, B->data, B->c, O.data, O.count};
            nqnx_gemm(&req);
        } else {
            O.data = (double*)malloc(O.count * sizeof(double));
            for (size_t j=0; j<O.count; ++j) {
                double z = A->data[j];
                if (strcmp(op,"Relu")==0) O.data[j] = z > 0.0 ? z : 0.0;
                else if (strcmp(op,"Add")==0 && B) O.data[j] = z + B->data[j];
                else if (strcmp(op,"Sub")==0 && B) O.data[j] = z - B->data[j];
                else if (strcmp(op,"Mul")==0 && B) O.data[j] = z * B->data[j];
                else if (strcmp(op,"Div")==0 && B) O.data[j] = z / B->data[j];
                else O.data[j] = z;
            }
        }
        env[env_n++] = O;
    }

    GSlot* out_s = g_find(env, env_n, outputs->arr[0].sval);
    *out_len = out_s->count;
    intptr_t rc = (output_capacity >= *out_len) ? NANAA_OK : NANAA_ERR_INVALID;
    if (rc == NANAA_OK && *out_len > 0 && output_data) memcpy(output_data, out_s->data, *out_len * sizeof(double));
    for (size_t j=0; j<env_n; ++j) { free(env[j].name); free(env[j].data); }
    free(env); free(raw); nq_free(&meta);
    return rc;
}

/* --- External Transformer Executor --- */
typedef struct {
    char* name; size_t rows, cols; int is_b158; int is_t5; double scale;
    uint8_t* b158_raw; size_t b158_len; uint8_t* t5_raw; size_t t5_len; double* f64;
} ExtT;

static ExtT* find_ext(ExtT* ts, size_t n, const char* name) {
    for (size_t i=0; i<n; ++i) if (strcmp(ts[i].name, name)==0) return &ts[i];
    return NULL;
}

static int ext_matvec(const ExtT* w, const double* x, double* out) {
    if (w->is_b158) {
        return (nanaa_ternary_matvec_f64(w->b158_raw, w->b158_len, w->rows, w->cols, w->scale, x, out, w->rows) == NANAA_OK) ? 0 : -1;
    }
    if (w->is_t5) {
        return (nanaa_ternary_matvec_t5_f64(w->t5_raw, w->t5_len, w->rows, w->cols, w->scale, x, out, w->rows) == NANAA_OK) ? 0 : -1;
    }
    for (size_t r=0; r<w->rows; ++r) out[r] = nanaa_dot_f64(w->f64 + r * w->cols, x, w->cols, NANAA_ARCH_AUTO);
    return 0;
}

static void ext_rmsnorm(const ExtT* w, const double* x, double* out, size_t n, double eps) {
    double ss = 0.0; for (size_t i=0; i<n; ++i) ss += x[i] * x[i];
    double inv = 1.0 / sqrt(ss / (double)n + eps);
    for (size_t i=0; i<n; ++i) {
        double wi;
        if (w->is_b158) {
            uint8_t code = (w->b158_raw[i>>2] >> ((i&3U)*2U)) & 3U;
            wi = (code == 1U ? 1.0 : code == 3U ? -1.0 : 0.0) * w->scale;
        } else if (w->is_t5) {
            uint8_t packed = w->t5_raw[i / 5];
            for (size_t d = 0; d < i % 5; ++d) packed = (uint8_t)(packed / 3U);
            wi = ((double)(packed % 3U) - 1.0) * w->scale;
        } else wi = w->f64[i];
        out[i] = x[i] * inv * wi;
    }
}

intptr_t nanaa_generate_transformer(
    const char* model_dir, const int32_t* prompt_tokens, size_t prompt_len,
    size_t new_tokens, int32_t* out_tokens, size_t out_capacity) {
    if (!model_dir || !prompt_tokens || prompt_len == 0 || out_capacity < new_tokens) return NANAA_ERR_INVALID;
    char pbuf[1024]; snprintf(pbuf, sizeof(pbuf), "%s/model.nqonl", model_dir);
    size_t mlen = 0; uint8_t* mraw = read_all(pbuf, &mlen);
    NqVal cfg = nq_make(NQ_NULL), tdescs = nq_make(NQ_ARR);
    if (mraw) {
        const char* cur=(const char*)mraw, *end=cur+mlen; int got=0;
        while (cur < end) {
            const char* nl=(const char*)memchr(cur,'\n',(size_t)(end-cur));
            size_t ll=nl?(size_t)(nl-cur):(size_t)(end-cur);
            if (ll>0) {
                NqVal r; if (parse_nqonl_c(cur,ll,&r)!=0){free(mraw);nq_free(&cfg);nq_free(&tdescs);return NANAA_ERR_FORMAT;}
                const NqVal* rec=nq_get(&r,"record");
                if (!got && rec && strcmp(rec->sval,"model")==0){cfg=nq_clone(nq_get(&r,"config"));got=1;}
                else if (got && rec && strcmp(rec->sval,"tensor")==0){nq_push(&tdescs,nq_clone(nq_get(&r,"value")));}
                nq_free(&r);
            }
            cur=nl?nl+1:end;
        }
        free(mraw); if (!got){nq_free(&cfg);nq_free(&tdescs);return NANAA_ERR_FORMAT;}
    } else return NANAA_ERR_IO;

    size_t vocab=(size_t)nq_get(&cfg,"vocab")->ival, hidden=(size_t)nq_get(&cfg,"hidden")->ival;
    size_t heads=(size_t)nq_get(&cfg,"heads")->ival, layers=(size_t)nq_get(&cfg,"layers")->ival;
    size_t ffn=(size_t)nq_get(&cfg,"ffn")->ival, context=(size_t)nq_get(&cfg,"context")->ival;
    double eps=nq_get(&cfg,"epsilon")->dval, rope_theta=nq_get(&cfg,"rope_theta")->dval;
    nq_free(&cfg);
    if (!vocab || !hidden || !heads || hidden % heads != 0 || prompt_len + new_tokens > context) {
        nq_free(&tdescs); return NANAA_ERR_FORMAT;
    }
    size_t hd = hidden / heads;

    ExtT* ts = (ExtT*)calloc(tdescs.arr_len, sizeof(ExtT));
    size_t tn = tdescs.arr_len;
    for (size_t i=0; i<tn; ++i) {
        const NqVal* td = &tdescs.arr[i];
        const NqVal* sh = nq_get(td, "shape");
        const char* dt = nq_get(td, "dtype")->sval;
        const NqVal* scv = nq_get(td, "scale");
        ts[i].name = cstrdup(nq_get(td, "name")->sval);
        ts[i].rows = (size_t)sh->arr[0].ival;
        ts[i].cols = (sh->arr_len > 1) ? (size_t)sh->arr[1].ival : 1;
        ts[i].scale = scv ? scv->dval : 1.0;

        char wpath[1024]; snprintf(wpath, sizeof(wpath), "%s/%s", model_dir, nq_get(td, "file")->sval);
        size_t wlen = 0; uint8_t* wraw = read_all(wpath, &wlen);
        char hbuf[65]; sha256_hex(wraw, wlen, hbuf);
        if (!wraw || strcmp(hbuf, nq_get(td, "sha256")->sval) != 0) { free(wraw); return NANAA_ERR_FORMAT; }
        if (strcmp(dt, "b158") == 0) {
            ts[i].is_b158 = 1; ts[i].b158_raw = wraw; ts[i].b158_len = wlen;
        } else if (strcmp(dt, "t5") == 0) {
            ts[i].is_t5 = 1; ts[i].t5_raw = wraw; ts[i].t5_len = wlen;
        } else {
            size_t cnt = ts[i].rows * ts[i].cols;
            float* f32 = (float*)malloc(cnt * sizeof(float));
            unpack_f32(wraw, wlen, dt, cnt, ts[i].scale, scv != NULL, f32);
            free(wraw);
            ts[i].f64 = (double*)malloc(cnt * sizeof(double));
            for (size_t j=0; j<cnt; ++j) ts[i].f64[j] = (double)f32[j];
            free(f32);
        }
    }
    nq_free(&tdescs);

    double* k_cache = (double*)calloc(layers * context * hidden, sizeof(double));
    double* v_cache = (double*)calloc(layers * context * hidden, sizeof(double));
    double* x = (double*)malloc(hidden * sizeof(double));
    double* z = (double*)malloc(hidden * sizeof(double));
    double* q = (double*)malloc(hidden * sizeof(double));
    double* k = (double*)malloc(hidden * sizeof(double));
    double* v = (double*)malloc(hidden * sizeof(double));
    double* att = (double*)malloc(hidden * sizeof(double));
    double* o_proj = (double*)malloc(hidden * sizeof(double));
    double* g = (double*)malloc(ffn * sizeof(double));
    double* up = (double*)malloc(ffn * sizeof(double));
    double* ffn_in = (double*)malloc(ffn * sizeof(double));
    double* down = (double*)malloc(hidden * sizeof(double));
    double* logits = (double*)malloc(vocab * sizeof(double));
    double* scores = (double*)malloc(context * sizeof(double));
    double* inv_freq = (double*)malloc((hd / 2) * sizeof(double));
    for (size_t i=0; i<hd/2; ++i) inv_freq[i] = pow(rope_theta, -(double)(2*i)/(double)hd);

    const ExtT* emb = find_ext(ts, tn, "embedding");
    const ExtT* fnm = find_ext(ts, tn, "final_norm");
    const ExtT* lmh = find_ext(ts, tn, "lm_head");

    size_t pos = 0;
    for (size_t step = 0; step < prompt_len + new_tokens; ++step) {
        int32_t tok = (step < prompt_len) ? prompt_tokens[step] : out_tokens[step - prompt_len];
        if (tok < 0 || (size_t)tok >= vocab) return NANAA_ERR_FORMAT;
        if (emb->is_b158 || emb->is_t5) {
            size_t base = (size_t)tok * hidden;
            for (size_t i=0; i<hidden; ++i) {
                size_t idx = base + i;
                if (emb->is_b158) {
                    uint8_t code = (emb->b158_raw[idx>>2]>>((idx&3U)*2U))&3U;
                    x[i] = (code==1 ? 1.0 : code==3 ? -1.0 : 0.0) * emb->scale;
                } else {
                    uint8_t packed = emb->t5_raw[idx / 5];
                    for (size_t d = 0; d < idx % 5; ++d) packed = (uint8_t)(packed / 3U);
                    x[i] = ((double)(packed % 3U) - 1.0) * emb->scale;
                }
            }
        } else memcpy(x, emb->f64 + (size_t)tok * hidden, hidden * sizeof(double));

        for (size_t l=0; l<layers; ++l) {
            char nm[64];
            snprintf(nm, sizeof(nm), "layer.%zu.attn_norm", l); ext_rmsnorm(find_ext(ts,tn,nm), x, z, hidden, eps);
            snprintf(nm, sizeof(nm), "layer.%zu.q", l); ext_matvec(find_ext(ts,tn,nm), z, q);
            snprintf(nm, sizeof(nm), "layer.%zu.k", l); ext_matvec(find_ext(ts,tn,nm), z, k);
            snprintf(nm, sizeof(nm), "layer.%zu.v", l); ext_matvec(find_ext(ts,tn,nm), z, v);
            for (size_t h=0; h<heads; ++h) {
                for (size_t i=0; i<hd/2; ++i) {
                    double ang = inv_freq[i]*(double)pos, co=cos(ang), si=sin(ang);
                    double q0=q[h*hd+2*i], q1=q[h*hd+2*i+1], k0=k[h*hd+2*i], k1=k[h*hd+2*i+1];
                    q[h*hd+2*i]=q0*co-q1*si; q[h*hd+2*i+1]=q0*si+q1*co;
                    k[h*hd+2*i]=k0*co-k1*si; k[h*hd+2*i+1]=k0*si+k1*co;
                }
            }
            memcpy(k_cache + (l*context+pos)*hidden, k, hidden*sizeof(double));
            memcpy(v_cache + (l*context+pos)*hidden, v, hidden*sizeof(double));
            memset(att, 0, hidden*sizeof(double));
            double isd = 1.0 / sqrt((double)hd);
            for (size_t h=0; h<heads; ++h) {
                double mx = -INFINITY;
                for (size_t t=0; t<=pos; ++t) {
                    double dot = nanaa_dot_f64(q + h*hd, k_cache + (l*context+t)*hidden + h*hd, hd, NANAA_ARCH_AUTO);
                    scores[t] = dot * isd; if (scores[t] > mx) mx = scores[t];
                }
                double sum = 0.0;
                for (size_t t=0; t<=pos; ++t) { scores[t] = exp(scores[t]-mx); sum += scores[t]; }
                for (size_t t=0; t<=pos; ++t) {
                    double w = scores[t] / sum;
                    const double* vt = v_cache + (l*context+t)*hidden + h*hd;
                    for (size_t d=0; d<hd; ++d) att[h*hd+d] += w * vt[d];
                }
            }
            snprintf(nm, sizeof(nm), "layer.%zu.o", l); ext_matvec(find_ext(ts,tn,nm), att, o_proj);
            for (size_t i=0; i<hidden; ++i) x[i] += o_proj[i];
            snprintf(nm, sizeof(nm), "layer.%zu.ffn_norm", l); ext_rmsnorm(find_ext(ts,tn,nm), x, z, hidden, eps);
            snprintf(nm, sizeof(nm), "layer.%zu.gate", l); ext_matvec(find_ext(ts,tn,nm), z, g);
            snprintf(nm, sizeof(nm), "layer.%zu.up", l); ext_matvec(find_ext(ts,tn,nm), z, up);
            for (size_t i=0; i<ffn; ++i) {
                double gc = g[i] < -80.0 ? -80.0 : (g[i] > 80.0 ? 80.0 : g[i]);
                ffn_in[i] = (g[i] / (1.0 + exp(-gc))) * up[i];
            }
            snprintf(nm, sizeof(nm), "layer.%zu.down", l); ext_matvec(find_ext(ts,tn,nm), ffn_in, down);
            for (size_t i=0; i<hidden; ++i) x[i] += down[i];
        }
        ext_rmsnorm(fnm, x, z, hidden, eps);
        ext_matvec(lmh, z, logits);
        if (step + 1 >= prompt_len && (step + 1 - prompt_len) < new_tokens) {
            size_t best = 0; for (size_t v_i=1; v_i<vocab; ++v_i) if (logits[v_i] > logits[best]) best = v_i;
            out_tokens[step + 1 - prompt_len] = (int32_t)best;
        }
        pos++;
    }

    for (size_t i=0; i<tn; ++i) { free(ts[i].name); free(ts[i].b158_raw); free(ts[i].t5_raw); free(ts[i].f64); }
    free(ts); free(k_cache); free(v_cache); free(x); free(z); free(q); free(k); free(v);
    free(att); free(o_proj); free(g); free(up); free(ffn_in); free(down); free(logits); free(scores); free(inv_freq);
    return NANAA_OK;
}

/* --- Direct Zero-Intermediate NQSVBE & NQONLE Buffer Parsers for NANAA --- */
static int na_rd_uv(const uint8_t** p, const uint8_t* end, uint64_t* out) {
    uint64_t v = 0; int s = 0;
    while (*p < end && s < 64) {
        uint8_t b = *(*p)++;
        v |= (uint64_t)(b & 0x7FU) << s;
        if ((b & 0x80U) == 0) { *out = v; return 0; }
        s += 7;
    }
    return -1;
}
static inline int64_t na_zz_dec(uint64_t u) { return (int64_t)((u >> 1) ^ (~(u & 1ULL) + 1ULL)); }
static inline int na_rd_sv(const uint8_t** p, const uint8_t* end, int64_t* out) {
    uint64_t u = 0; if (na_rd_uv(p, end, &u) != 0) return -1; *out = na_zz_dec(u); return 0;
}

typedef size_t (*na_zdecomp_fn)(void*, size_t, const void*, size_t);
typedef unsigned (*na_ziserr_fn)(size_t);
static pthread_once_t g_na_zonce = PTHREAD_ONCE_INIT;
static na_zdecomp_fn g_na_zdecomp = NULL;
static na_ziserr_fn g_na_ziserr = NULL;
static void na_load_zstd(void) {
    void* h = dlopen("libzstd.so.1", RTLD_LAZY | RTLD_LOCAL);
    if (!h) return;
    g_na_zdecomp = (na_zdecomp_fn)dlsym(h, "ZSTD_decompress");
    g_na_ziserr = (na_ziserr_fn)dlsym(h, "ZSTD_isError");
}

static uint8_t* na_decomp_framed(const uint8_t** p, const uint8_t* end, size_t* out_len) {
    pthread_once(&g_na_zonce, na_load_zstd);
    if (*p >= end) return NULL;
    uint8_t codec = *(*p)++;
    uint64_t rlen = 0, clen = 0;
    if (na_rd_uv(p, end, &rlen) != 0 || na_rd_uv(p, end, &clen) != 0 || clen > (uint64_t)(end - *p)) return NULL;
    uint8_t* dst = (uint8_t*)malloc((size_t)(rlen ? rlen : 1));
    if (!dst) return NULL;
    if (rlen == 0) { *p += clen; *out_len = 0; return dst; }
    if (codec == 0) {
        size_t got = (size_t)rlen;
        if (BrotliDecoderDecompress((size_t)clen, *p, &got, dst) != BROTLI_DECODER_RESULT_SUCCESS || got != rlen) {
            free(dst); return NULL;
        }
    } else if (codec == 1) {
        if (!g_na_zdecomp || !g_na_ziserr || g_na_ziserr(g_na_zdecomp(dst, (size_t)rlen, *p, (size_t)clen))) {
            free(dst); return NULL;
        }
    } else if (codec == 2) {
        memcpy(dst, *p, (size_t)rlen);
    } else { free(dst); return NULL; }
    *p += clen;
    *out_len = (size_t)rlen;
    return dst;
}

static int na_bitunpack_u64(const uint8_t* src, size_t src_len, size_t n, uint8_t bw, uint64_t* out) {
    if (bw > 64) return -1;
    if (bw == 0) { memset(out, 0, n * sizeof(uint64_t)); return 0; }
    size_t need = (n * (size_t)bw + 7) / 8;
    if (src_len < need) return -1;
    if (bw == 2) {
        for (size_t i = 0; i < n; ++i) out[i] = (src[i >> 2] >> ((i & 3) * 2)) & 3U;
        return 0;
    }
    if (bw == 8) { for (size_t i = 0; i < n; ++i) out[i] = src[i]; return 0; }
    uint64_t mask = (bw == 64) ? ~0ULL : ((1ULL << bw) - 1ULL);
    size_t bp = 0;
    for (size_t i = 0; i < n; ++i) {
        size_t p = bp >> 3; unsigned o = (unsigned)(bp & 7U);
        uint64_t lo = 0;
        for (size_t k = 0; k < 8 && p + k < src_len; ++k) lo |= (uint64_t)src[p + k] << (k * 8);
        uint64_t v = lo >> o;
        if (o + bw > 64 && p + 8 < src_len) v |= (uint64_t)src[p + 8] << (64 - o);
        out[i] = v & mask;
        bp += bw;
    }
    return 0;
}

intptr_t nanaa_parse_nqsvbe_to_buffers(
    const uint8_t* buf, size_t len, NanaaColOut* cols_out, size_t max_cols,
    size_t* out_nrows, size_t* out_ncols, uint32_t* out_format_ver) {
    if (!buf) return NANAA_ERR_INVALID;
    int fmt = nanaa_noqeri_validate_nqsvbe(buf, len);
    if (fmt < 1) return NANAA_ERR_FORMAT;
    if (out_format_ver) *out_format_ver = (uint32_t)fmt;
    if (fmt == 1) {
        /* NQSVB001 schema length */
        if (out_nrows) *out_nrows = 0;
        if (out_ncols) *out_ncols = 0;
        return NANAA_OK;
    }

    const uint8_t *sch_p=NULL, *dict_p=NULL, *idx_p=NULL, *pay_p=NULL;
    size_t sch_l=0, dict_l=0, idx_l=0, pay_l=0;
    if (fmt == 2) {
        uint32_t sl=rd32(buf+8), dl=rd32(buf+12), il=rd32(buf+16); uint64_t pl=rd64(buf+20);
        sch_p=buf+28; sch_l=sl; dict_p=sch_p+sl; dict_l=dl; idx_p=dict_p+dl; idx_l=il; pay_p=idx_p+il; pay_l=(size_t)pl;
    } else {
        uint32_t sc = rd32(buf + 20);
        for (uint32_t i=0; i<sc; ++i) {
            const uint8_t* e = buf + 64 + i * 32;
            uint16_t k = rd16(e); uint64_t off = rd64(e+8), sz = rd64(e+16);
            if (off + sz > len) return NANAA_ERR_FORMAT;
            if (k == 0x200) { sch_p = buf+off; sch_l = (size_t)sz; }
            else if (k == 0x201) { dict_p = buf+off; dict_l = (size_t)sz; }
            else if (k == 0x202) { idx_p = buf+off; idx_l = (size_t)sz; }
            else if (k == 0x203) { pay_p = buf+off; pay_l = (size_t)sz; }
        }
    }
    if (!sch_p || sch_l < 24 || !idx_p || !pay_p) return NANAA_ERR_FORMAT;
    const uint8_t *sp = sch_p + 8, *send = sch_p + sch_l;
    uint64_t nrows = rd64(sp); sp += 8; sp += 4;
    uint16_t ncols = rd16(sp); sp += 4;
    if (out_nrows) *out_nrows = (size_t)nrows;
    if (out_ncols) *out_ncols = ncols;
    if (!cols_out) return NANAA_OK;
    if (ncols > max_cols) return NANAA_ERR_INVALID;

    uint8_t* ctypes = (uint8_t*)calloc(ncols, 1);
    for (uint16_t c=0; c<ncols; ++c) {
        if (sp + 2 > send) { free(ctypes); return NANAA_ERR_FORMAT; }
        uint16_t nl = rd16(sp); sp += 2;
        if (sp + nl + 27 > send) { free(ctypes); return NANAA_ERR_FORMAT; }
        sp += nl; ctypes[c] = *sp; sp += 27;
    }

    uint32_t nb = rd32(idx_p);
    const uint8_t* ip = idx_p + 4;
    size_t row_off = 0;
    for (uint32_t b=0; b<nb; ++b) {
        uint64_t bfirst=rd64(ip); uint32_t bcnt=rd32(ip+8); uint64_t boff=rd64(ip+12); uint32_t blen=rd32(ip+20);
        (void)bfirst;
        ip += 32 + ncols;
        if (boff + blen > pay_l) { free(ctypes); return NANAA_ERR_FORMAT; }
        const uint8_t *p = pay_p + boff, *end = p + blen;
        for (uint16_t c=0; c<ncols; ++c) {
            if (p >= end) { free(ctypes); return NANAA_ERR_FORMAT; }
            uint8_t vmode = *p++;
            if (vmode == 1) { /* NULL_ALL */ }
            else if (vmode == 2) { uint64_t nc=0, d=0; na_rd_uv(&p, end, &nc); for(uint64_t z=0; z<nc; ++z) na_rd_uv(&p, end, &d); }
            else if (vmode == 3) { p += (bcnt + 7) / 8; }
            if (p >= end) { free(ctypes); return NANAA_ERR_FORMAT; }
            uint8_t enc = *p++;
            NanaaColOut* co = &cols_out[c];
            if (ctypes[c] == 1) { /* BOOL */
                if (enc == 1) {
                    uint8_t v = *p++;
                    if (co->bool_out) memset(co->bool_out + row_off, v ? 1 : 0, bcnt);
                } else if (enc == 4) {
                    uint8_t bw = *p++; (void)bw;
                    size_t bytes = (bcnt + 7) / 8;
                    if (co->bool_out) for (size_t i=0; i<bcnt; ++i) co->bool_out[row_off + i] = (p[i >> 3] >> (i & 7)) & 1U;
                    p += bytes;
                } else if (enc == 3) {
                    uint8_t cur = *p++; size_t pos = 0;
                    while (pos < bcnt) {
                        uint64_t rl=0; na_rd_uv(&p, end, &rl);
                        if (co->bool_out) memset(co->bool_out + row_off + pos, cur, (size_t)rl);
                        pos += (size_t)rl; cur ^= 1U;
                    }
                } else if (enc == 11) {
                    uint8_t mode = *p++; uint64_t mc=0; na_rd_uv(&p, end, &mc);
                    if (co->bool_out) memset(co->bool_out + row_off, mode, bcnt);
                    size_t pos = 0;
                    for (uint64_t k=0; k<mc; ++k) { uint64_t d=0; na_rd_uv(&p, end, &d); pos+=(size_t)d; if(co->bool_out && pos<bcnt) co->bool_out[row_off+pos]=mode^1U; }
                } else { free(ctypes); return NANAA_ERR_FORMAT; }
            } else if (ctypes[c] == 0) { /* STR */
                if (enc == 1) {
                    uint64_t sl=0; na_rd_uv(&p, end, &sl);
                    uint32_t bo=(uint32_t)co->str_arena_used;
                    if (co->str_arena && co->str_arena_used + sl <= co->str_arena_cap) {
                        if (sl) memcpy(co->str_arena + bo, p, (size_t)sl);
                        co->str_arena_used += (size_t)sl;
                    }
                    for (size_t i=0; i<bcnt; ++i) {
                        if (co->str_offsets) co->str_offsets[row_off+i] = bo;
                        if (co->str_lens) co->str_lens[row_off+i] = (uint32_t)sl;
                        if (co->dict_codes_out) co->dict_codes_out[row_off+i] = 0;
                    }
                    p += sl;
                } else if (enc == 8) {
                    uint64_t doff=0; na_rd_uv(&p, end, &doff); uint8_t bw = *p++;
                    size_t need = (bcnt * (size_t)bw + 7) / 8;
                    if (co->dict_codes_out) {
                        uint64_t* tmp = (uint64_t*)malloc(bcnt * sizeof(uint64_t));
                        na_bitunpack_u64(p, need, bcnt, bw, tmp);
                        for (size_t i=0; i<bcnt; ++i) co->dict_codes_out[row_off+i] = (uint32_t)tmp[i];
                        free(tmp);
                    }
                    p += need;
                    (void)dict_p; (void)dict_l;
                } else if (enc == 12) {
                    size_t gl=0; uint8_t* raw = na_decomp_framed(&p, end, &gl);
                    free(raw);
                } else { free(ctypes); return NANAA_ERR_FORMAT; }
            } else if (ctypes[c] == 4 || ctypes[c] == 5) { /* F64/F32 */
                if (enc == 1) {
                    uint64_t u=rd64(p); p+=8; double d; memcpy(&d, &u, 8);
                    if (co->f64_out) for(size_t i=0; i<bcnt; ++i) co->f64_out[row_off+i] = d;
                    if (co->f32_out) { float f=(float)d; for(size_t i=0; i<bcnt; ++i) co->f32_out[row_off+i] = f; }
                } else if (enc == 10) {
                    uint8_t sub = *p++;
                    if (sub == 1) {
                        size_t gl=0; uint8_t* split = na_decomp_framed(&p, end, &gl);
                        if (!split || gl != bcnt * 8) { free(split); free(ctypes); return NANAA_ERR_FORMAT; }
                        for (size_t i=0; i<bcnt; ++i) {
                            uint64_t ui=0; for(size_t k=0;k<8;++k) ui|=(uint64_t)split[k*bcnt+i]<<(k*8);
                            double d; memcpy(&d,&ui,8);
                            if (co->f64_out) co->f64_out[row_off+i] = d;
                            if (co->f32_out) co->f32_out[row_off+i] = (float)d;
                        }
                        free(split);
                    } else { free(ctypes); return NANAA_ERR_FORMAT; }
                }
            } else { /* INT */
                if (enc == 1) {
                    int64_t v=0; na_rd_sv(&p, end, &v);
                    if (co->i64_out) for(size_t i=0; i<bcnt; ++i) co->i64_out[row_off+i] = v;
                } else if (enc == 2) {
                    int64_t st=0, step=0; na_rd_sv(&p, end, &st); na_rd_sv(&p, end, &step);
                    if (co->i64_out) for(size_t i=0; i<bcnt; ++i) co->i64_out[row_off+i] = st + (int64_t)i * step;
                } else if (enc == 4) {
                    int64_t mn=0; na_rd_sv(&p, end, &mn); uint8_t bw = *p++;
                    size_t need = (bcnt * (size_t)bw + 7) / 8;
                    if (co->i64_out) {
                        uint64_t* tmp = (uint64_t*)malloc(bcnt * sizeof(uint64_t));
                        na_bitunpack_u64(p, need, bcnt, bw, tmp);
                        for (size_t i=0; i<bcnt; ++i) co->i64_out[row_off+i] = mn + (int64_t)tmp[i];
                        free(tmp);
                    }
                    p += need;
                } else if (enc == 0) {
                    if (co->i64_out) memcpy(co->i64_out + row_off, p, bcnt * 8);
                    p += bcnt * 8;
                } else { free(ctypes); return NANAA_ERR_FORMAT; }
            }
        }
        row_off += bcnt;
    }
    free(ctypes);
    return NANAA_OK;
}

intptr_t nanaa_parse_nqonle_to_tokens(
    const uint8_t* buf, size_t len, int64_t* out_tokens, size_t max_tokens,
    size_t* out_token_count, uint64_t* out_sample_offsets, size_t max_samples,
    size_t* out_sample_count, size_t* out_record_count, uint32_t* out_profile) {
    if (!buf) return NANAA_ERR_INVALID;
    if (nanaa_noqeri_validate_nqonle(buf, len) < 0) return NANAA_ERR_FORMAT;

    uint32_t sc = rd32(buf + 20);
    const uint8_t *s_hdr=NULL, *s_sch=NULL, *s_st=NULL, *s_nm=NULL, *s_cn=NULL, *s_idx=NULL;
    size_t l_hdr=0, l_sch=0, l_st=0, l_nm=0, l_cn=0;
    for (uint32_t i=0; i<sc; ++i) {
        const uint8_t* e = buf + 64 + i * 32;
        uint16_t k = rd16(e); uint64_t off = rd64(e+8), sz = rd64(e+16);
        if (off + sz > len) return NANAA_ERR_FORMAT;
        if (k == 0x300) { s_hdr=buf+off; l_hdr=(size_t)sz; }
        else if (k == 0x301) { s_sch=buf+off; l_sch=(size_t)sz; }
        else if (k == 0x303) { s_st=buf+off; l_st=(size_t)sz; }
        else if (k == 0x304) { s_nm=buf+off; l_nm=(size_t)sz; }
        else if (k == 0x305) { s_cn=buf+off; l_cn=(size_t)sz; }
        else if (k == 0x306) { s_idx=buf+off; }
    }
    if (!s_hdr || l_hdr < 22 || !s_sch || !s_st || !s_nm || !s_cn || !s_idx) return NANAA_ERR_FORMAT;
    if (out_profile) *out_profile = s_hdr[8];
    uint32_t bcnt = rd32(s_hdr + 10);
    uint64_t rcnt = rd64(s_hdr + 14);
    if (out_record_count) *out_record_count = (size_t)rcnt;
    if (!out_tokens) {
        if (out_token_count) *out_token_count = 0;
        if (out_sample_count) *out_sample_count = (size_t)rcnt;
        return NANAA_OK;
    }

    size_t sch_len=0, st_len=0, nm_len=0, cn_len=0;
    const uint8_t *p = s_sch;
    uint8_t* raw_sch = na_decomp_framed(&p, s_sch + l_sch, &sch_len);
    p = s_st; uint8_t* raw_st = na_decomp_framed(&p, s_st + l_st, &st_len);
    p = s_nm; uint8_t* raw_nm = na_decomp_framed(&p, s_nm + l_nm, &nm_len);
    p = s_cn; uint8_t* raw_cn = na_decomp_framed(&p, s_cn + l_cn, &cn_len);
    if (!raw_sch || !raw_st || !raw_nm || !raw_cn) {
        free(raw_sch); free(raw_st); free(raw_nm); free(raw_cn); return NANAA_ERR_FORMAT;
    }

    const uint8_t *sp = raw_sch, *send = raw_sch + sch_len;
    uint64_t nk = 0; na_rd_uv(&sp, send, &nk);
    uint32_t tok_ka = UINT32_MAX, tok_kb = UINT32_MAX;
    for (uint64_t i=0; i<nk; ++i) {
        uint64_t kl=0; na_rd_uv(&sp, send, &kl);
        if (kl == 6 && memcmp(sp, "tokens", 6) == 0) tok_ka = (uint32_t)i;
        if (kl == 9 && memcmp(sp, "input_ids", 9) == 0) tok_kb = (uint32_t)i;
        sp += kl;
    }
    uint64_t ns = 0; na_rd_uv(&sp, send, &ns);
    uint64_t* sh_offs = (uint64_t*)calloc((size_t)(ns ? ns : 1), sizeof(uint64_t));
    uint64_t* sh_lens = (uint64_t*)calloc((size_t)(ns ? ns : 1), sizeof(uint64_t));
    uint32_t* sh_keys = (uint32_t*)malloc((size_t)(sch_len + 4) * sizeof(uint32_t));
    size_t sh_used = 0;
    for (uint64_t i=0; i<ns; ++i) {
        uint64_t l=0; na_rd_uv(&sp, send, &l);
        sh_offs[i] = sh_used; sh_lens[i] = l;
        for (uint64_t j=0; j<l; ++j) { uint64_t kid=0; na_rd_uv(&sp, send, &kid); sh_keys[sh_used++] = (uint32_t)kid; }
    }

    size_t tcnt = 0, scnt = 0;
    const uint8_t *st = raw_st, *st_end = raw_st + st_len;
    const uint8_t *nm = raw_nm, *nm_end = raw_nm + nm_len;
    const uint8_t *cn = raw_cn, *cn_end = raw_cn + cn_len;
    for (uint32_t b=0; b<bcnt; ++b) {
        uint32_t rec_cnt = rd32(s_idx + b * 36 + 8);
        int64_t prev_int = 0;
        for (uint32_t r=0; r<rec_cnt; ++r) {
            if (out_sample_offsets && scnt < max_samples) out_sample_offsets[scnt] = (uint64_t)tcnt;
            scnt++;
            if (st < st_end && *st == 8) { /* OP_OBJ_SHAPE */
                st++; uint64_t sid=0; na_rd_uv(&st, st_end, &sid);
                for (uint64_t j=0; j<sh_lens[sid]; ++j) {
                    uint32_t kid = sh_keys[sh_offs[sid] + j];
                    uint8_t op = *st++;
                    if (op == 3) { int64_t d=0; na_rd_sv(&nm, nm_end, &d); prev_int += d; }
                    else if (op == 4) { uint64_t l=0; na_rd_uv(&nm, nm_end, &l); nm += l; }
                    else if (op == 5) { uint64_t vid=0; na_rd_uv(&st, st_end, &vid); }
                    else if (op == 6) { uint64_t l=0; na_rd_uv(&cn, cn_end, &l); cn += l; }
                    else if (op == 7) {
                        uint64_t ac=0; na_rd_uv(&st, st_end, &ac);
                        int capture = (kid == tok_ka || kid == tok_kb);
                        for (uint64_t e=0; e<ac; ++e) {
                            uint8_t eop = *st++;
                            if (eop == 3) {
                                int64_t d=0; na_rd_sv(&nm, nm_end, &d); prev_int += d;
                                if (capture && tcnt < max_tokens) out_tokens[tcnt++] = prev_int;
                                else if (capture) tcnt++;
                            } else if (eop == 5) { uint64_t vid=0; na_rd_uv(&st, st_end, &vid); }
                            else if (eop == 6) { uint64_t l=0; na_rd_uv(&cn, cn_end, &l); cn += l; }
                        }
                    }
                }
            }
        }
    }
    if (out_token_count) *out_token_count = tcnt;
    if (out_sample_count) *out_sample_count = scnt;
    free(sh_offs); free(sh_lens); free(sh_keys);
    free(raw_sch); free(raw_st); free(raw_nm); free(raw_cn);
    return (tcnt <= max_tokens) ? NANAA_OK : NANAA_ERR_INVALID;
}

