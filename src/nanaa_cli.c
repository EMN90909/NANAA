/* SPDX-License-Identifier: MIT
 * Pure C11 CLI for NANAA (Noqeri-Native BitNet 1.58-bit Engine). */
#include "nanaa.h"
#include "nanaa_kernels.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

extern int nanaa_noqeri_validate_nqnx_header(const uint8_t* buf, size_t len);
extern int nanaa_noqeri_validate_nqonl_line(const uint8_t* line, size_t len);
extern int nanaa_noqeri_validate_nqsvb(const uint8_t* buf, size_t len);
extern intptr_t nanaa_noqeri_count_nqsv_rows(const uint8_t* buf, size_t len);

static int is_dir(const char* p) {
    struct stat st;
    return (stat(p, &st) == 0 && S_ISDIR(st.st_mode));
}

static uint8_t* read_file(const char* p, size_t* out_len) {
    FILE* f = fopen(p, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    rewind(f);
    uint8_t* b = (uint8_t*)malloc((size_t)sz + 1);
    if (!b) { fclose(f); return NULL; }
    if (sz > 0 && fread(b, 1, (size_t)sz, f) != (size_t)sz) { free(b); fclose(f); return NULL; }
    b[sz] = '\0';
    fclose(f);
    *out_len = (size_t)sz;
    return b;
}

static size_t parse_doubles(const char* s, double* out, size_t cap) {
    size_t n = 0;
    const char* p = s;
    while (*p && n < cap) {
        char* ep = NULL;
        out[n++] = strtod(p, &ep);
        if (ep == p) break;
        p = (*ep == ',') ? ep + 1 : ep;
    }
    return n;
}

static size_t parse_ints(const char* s, int32_t* out, size_t cap) {
    size_t n = 0;
    const char* p = s;
    while (*p && n < cap) {
        char* ep = NULL;
        out[n++] = (int32_t)strtol(p, &ep, 10);
        if (ep == p) break;
        p = (*ep == ',') ? ep + 1 : ep;
    }
    return n;
}

static void usage(void) {
    fprintf(stderr,
        "NANAA - Noqeri-Native BitNet 1.58-bit Engine\n"
        "Usage:\n"
        "  nanaa compress <input.nqnx|input_dir> <output.nqnx|output_dir> [--all-weights]\n"
        "  nanaa inspect <model.nqnx|model_dir>\n"
        "  nanaa run <model.nqnx> --input <v0,v1,...>\n"
        "  nanaa generate <model_dir> --tokens <t0,t1,...> [--steps N]\n"
        "  nanaa parse-nqonl <file.nqonl>\n"
        "  nanaa parse-nqsv <file.nqsv>\n");
}

int main(int argc, char** argv) {
    if (argc < 2) { usage(); return 1; }
    const char* cmd = argv[1];

    if (strcmp(cmd, "compress") == 0 && argc >= 4) {
        int keep_norms = 1;
        for (int i = 4; i < argc; ++i) if (strcmp(argv[i], "--all-weights") == 0) keep_norms = 0;
        intptr_t rc = is_dir(argv[2])
            ? nanaa_compress_external_dir(argv[2], argv[3], keep_norms)
            : nanaa_compress_nqnx_file(argv[2], argv[3]);
        if (rc != NANAA_OK) { fprintf(stderr, "nanaa compress failed with status %ld\n", (long)rc); return 2; }
        printf("Compressed to BitNet b158: %s\n", argv[3]);
        return 0;
    }

    if (strcmp(cmd, "inspect") == 0 && argc >= 3) {
        if (is_dir(argv[2])) {
            char p[1024]; snprintf(p, sizeof(p), "%s/model.nqonl", argv[2]);
            size_t len = 0; uint8_t* raw = read_file(p, &len);
            if (!raw) { snprintf(p, sizeof(p), "%s/model.nqon", argv[2]); raw = read_file(p, &len); }
            if (!raw) { fprintf(stderr, "missing manifest in %s\n", argv[2]); return 2; }
            printf("External model manifest (%zu bytes)\n", len);
            free(raw);
            return 0;
        } else {
            size_t len = 0; uint8_t* raw = read_file(argv[2], &len);
            if (!raw) { fprintf(stderr, "failed to read %s\n", argv[2]); return 2; }
            if (nanaa_noqeri_validate_nqnx_header(raw, len) != 0) { free(raw); fprintf(stderr, "invalid NQNX container\n"); return 2; }
            uint32_t schema = (uint32_t)raw[16]|((uint32_t)raw[17]<<8)|((uint32_t)raw[18]<<16)|((uint32_t)raw[19]<<24);
            uint32_t secs = (uint32_t)raw[20]|((uint32_t)raw[21]<<8)|((uint32_t)raw[22]<<16)|((uint32_t)raw[23]<<24);
            printf("NQNX G1 container: schema=0x%x sections=%u bytes=%zu\n", schema, secs, len);
            free(raw);
            return 0;
        }
    }

    if (strcmp(cmd, "run") == 0 && argc >= 3) {
        double in_buf[4096], out_buf[4096];
        size_t in_len = 0, out_len = 0;
        for (int i = 3; i + 1 < argc; ++i) {
            if (strcmp(argv[i], "--input") == 0) in_len = parse_doubles(argv[++i], in_buf, 4096);
        }
        intptr_t rc = nanaa_run_nqnx_file(argv[2], in_buf, in_len, out_buf, 4096, &out_len);
        if (rc != NANAA_OK) { fprintf(stderr, "nanaa run failed with status %ld\n", (long)rc); return 2; }
        for (size_t i = 0; i < out_len; ++i) printf("%s%.17g", i ? "," : "", out_buf[i]);
        printf("\n");
        return 0;
    }

    if (strcmp(cmd, "generate") == 0 && argc >= 3) {
        int32_t prompt[1024], out_toks[1024];
        size_t plen = 0, steps = 4;
        for (int i = 3; i + 1 < argc; ++i) {
            if (strcmp(argv[i], "--tokens") == 0) plen = parse_ints(argv[++i], prompt, 1024);
            else if (strcmp(argv[i], "--steps") == 0) steps = (size_t)strtoul(argv[++i], NULL, 10);
        }
        intptr_t rc = nanaa_generate_transformer(argv[2], prompt, plen, steps, out_toks, 1024);
        if (rc != NANAA_OK) { fprintf(stderr, "nanaa generate failed with status %ld\n", (long)rc); return 2; }
        for (size_t i = 0; i < steps; ++i) printf("%s%d", i ? "," : "", out_toks[i]);
        printf("\n");
        return 0;
    }

    if (strcmp(cmd, "parse-nqonl") == 0 && argc >= 3) {
        size_t len = 0; uint8_t* raw = read_file(argv[2], &len);
        if (!raw) return 2;
        size_t count = 0;
        const char* cur = (const char*)raw, *end = cur + len;
        while (cur < end) {
            const char* nl = (const char*)memchr(cur, '\n', (size_t)(end - cur));
            size_t ll = nl ? (size_t)(nl - cur) : (size_t)(end - cur);
            if (ll > 0 && cur[ll - 1] == '\r') ll--;
            if (ll > 0) {
                if (nanaa_noqeri_validate_nqonl_line((const uint8_t*)cur, ll) != 0) { free(raw); return 2; }
                count++;
            }
            cur = nl ? nl + 1 : end;
        }
        printf("Valid NQONL records: %zu\n", count);
        free(raw);
        return 0;
    }

    if (strcmp(cmd, "parse-nqsvb") == 0 && argc >= 3) {
        size_t len = 0; uint8_t* raw = read_file(argv[2], &len);
        if (!raw) return 2;
        if (nanaa_noqeri_validate_nqsvb(raw, len) != 0) { free(raw); fprintf(stderr, "invalid NQSVB001 file\n"); return 2; }
        uint32_t slen = (uint32_t)raw[8]|((uint32_t)raw[9]<<8)|((uint32_t)raw[10]<<16)|((uint32_t)raw[11]<<24);
        printf("Valid NQSVB001: schema=%u bytes, total=%zu bytes\n", slen, len);
        free(raw);
        return 0;
    }

    if (strcmp(cmd, "parse-nqsvbe") == 0 && argc >= 3) {
        size_t len = 0; uint8_t* raw = read_file(argv[2], &len);
        if (!raw) return 2;
        size_t nrows = 0, ncols = 0; uint32_t ver = 0;
        if (nanaa_parse_nqsvbe_to_buffers(raw, len, NULL, 0, &nrows, &ncols, &ver) != NANAA_OK) {
            free(raw); fprintf(stderr, "invalid NQSVB002/NQSVBE01 file\n"); return 2;
        }
        printf("Valid %s: %zu columns, %zu rows, total=%zu bytes\n",
               ver == 3 ? "NQSVBE01" : (ver == 2 ? "NQSVB002" : "NQSVB001"), ncols, nrows, len);
        free(raw);
        return 0;
    }

    if (strcmp(cmd, "parse-nqonle") == 0 && argc >= 3) {
        size_t len = 0; uint8_t* raw = read_file(argv[2], &len);
        if (!raw) return 2;
        size_t rcnt = 0; uint32_t prof = 0;
        if (nanaa_parse_nqonle_to_tokens(raw, len, NULL, 0, NULL, NULL, 0, NULL, &rcnt, &prof) != NANAA_OK) {
            free(raw); fprintf(stderr, "invalid NQONLE/NQONLB file\n"); return 2;
        }
        printf("Valid NQONLE/NQONLB: profile=%u, records=%zu, total=%zu bytes\n", prof, rcnt, len);
        free(raw);
        return 0;
    }

    if (strcmp(cmd, "parse-nqsv") == 0 && argc >= 3) {
        size_t len = 0; uint8_t* raw = read_file(argv[2], &len);
        if (!raw) return 2;
        intptr_t rows = nanaa_noqeri_count_nqsv_rows(raw, len);
        if (rows < 0) { free(raw); fprintf(stderr, "invalid NQSV file\n"); return 2; }
        size_t cols = 0;
        const char* p = (const char*)raw, *end = p + len;
        while (p < end && *p != '\n' && *p != '\r') {
            while (p < end && *p == ' ') p++;
            if (p < end && *p != '\n' && *p != '\r') { cols++; while (p < end && *p != ' ' && *p != '\n' && *p != '\r') p++; }
        }
        printf("Valid NQSV: %zu columns, %ld rows\n", cols, rows > 0 ? (long)(rows - 1) : 0L);
        free(raw);
        return 0;
    }

    if (strcmp(cmd, "parse-csv") == 0 || strcmp(cmd, "parse-tsv") == 0) {
        if (argc < 3) { usage(); return 1; }
        size_t len = 0; uint8_t* raw = read_file(argv[2], &len);
        if (!raw) return 2;
        char sep = (strcmp(cmd, "parse-tsv") == 0) ? '\t' : ',';
        size_t rows = 0, cols = 0;
        const char* cur = (const char*)raw, *end = cur + len;
        while (cur < end) {
            const char* nl = (const char*)memchr(cur, '\n', (size_t)(end - cur));
            size_t ll = nl ? (size_t)(nl - cur) : (size_t)(end - cur);
            if (ll > 0 && cur[ll - 1] == '\r') ll--;
            if (ll > 0) {
                if (rows == 0) {
                    cols = 1;
                    int q = 0;
                    for (size_t i = 0; i < ll; ++i) {
                        if (cur[i] == '"') q = !q;
                        else if (!q && cur[i] == sep) cols++;
                    }
                }
                rows++;
            }
            cur = nl ? nl + 1 : end;
        }
        printf("Valid %s: %zu columns, %zu rows\n", (sep == '\t') ? "TSV" : "CSV", cols, rows > 0 ? rows - 1 : 0);
        free(raw);
        return 0;
    }

    if (strcmp(cmd, "parse-jsonl") == 0 && argc >= 3) {
        size_t len = 0; uint8_t* raw = read_file(argv[2], &len);
        if (!raw) return 2;
        size_t count = 0;
        const char* cur = (const char*)raw, *end = cur + len;
        while (cur < end) {
            const char* nl = (const char*)memchr(cur, '\n', (size_t)(end - cur));
            size_t ll = nl ? (size_t)(nl - cur) : (size_t)(end - cur);
            if (ll > 0 && cur[ll - 1] == '\r') ll--;
            if (ll > 0) {
                if (cur[0] != '{' || cur[ll - 1] != '}') { free(raw); fprintf(stderr, "invalid JSONL line\n"); return 2; }
                count++;
            }
            cur = nl ? nl + 1 : end;
        }
        printf("Valid JSONL records: %zu\n", count);
        free(raw);
        return 0;
    }

    usage();
    return 1;
}
