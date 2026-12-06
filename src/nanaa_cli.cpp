#include "nanaa.h"
#include "nanaa_formats.hpp"

#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

std::vector<double> parse_doubles(const std::string& s) {
    std::vector<double> out;
    std::istringstream iss(s);
    std::string tok;
    while (std::getline(iss, tok, ',')) {
        if (!tok.empty()) out.push_back(std::stod(tok));
    }
    return out;
}

std::vector<int32_t> parse_ints(const std::string& s) {
    std::vector<int32_t> out;
    std::istringstream iss(s);
    std::string tok;
    while (std::getline(iss, tok, ',')) {
        if (!tok.empty()) out.push_back(std::stoi(tok));
    }
    return out;
}

void print_usage() {
    std::cerr
        << "NANAA - Noqeri-Native BitNet 1.58-bit Engine\n"
        << "Usage:\n"
        << "  nanaa compress <input.nqnx|input_dir> <output.nqnx|output_dir> [--all-weights]\n"
        << "  nanaa inspect <model.nqnx|model_dir>\n"
        << "  nanaa run <model.nqnx> --input <v0,v1,...>\n"
        << "  nanaa generate <model_dir> --tokens <t0,t1,...> [--steps N]\n"
        << "  nanaa parse-nqonl <file.nqonl>\n"
        << "  nanaa parse-nqsv <file.nqsv>\n";
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        print_usage();
        return 1;
    }
    std::string cmd = argv[1];

    if (cmd == "compress" && argc >= 4) {
        std::string in_path = argv[2];
        std::string out_path = argv[3];
        int keep_norms = 1;
        for (int i = 4; i < argc; ++i) {
            if (std::string(argv[i]) == "--all-weights") keep_norms = 0;
        }
        intptr_t rc = fs::is_directory(in_path)
            ? nanaa_compress_external_dir(in_path.c_str(), out_path.c_str(), keep_norms)
            : nanaa_compress_nqnx_file(in_path.c_str(), out_path.c_str());
        if (rc != NANAA_OK) {
            std::cerr << "nanaa compress failed with status " << rc << "\n";
            return 2;
        }
        std::cout << "Compressed to BitNet b158: " << out_path << "\n";
        return 0;
    }

    if (cmd == "inspect" && argc >= 3) {
        std::string path = argv[2];
        if (fs::is_directory(path)) {
            fs::path p = fs::path(path) / "model.nqonl";
            if (!fs::exists(p)) p = fs::path(path) / "model.nqon";
            std::vector<uint8_t> raw;
            std::string err;
            if (!nanaa::read_file_bytes(p.string(), raw, err)) {
                std::cerr << err << "\n";
                return 2;
            }
            std::cout << "External model manifest (" << p.filename().string() << ", "
                      << raw.size() << " bytes)\n";
            return 0;
        } else {
            std::vector<uint8_t> raw;
            std::string err;
            if (!nanaa::read_file_bytes(path, raw, err)) { std::cerr << err << "\n"; return 2; }
            nanaa::NqnxContainer c;
            if (!nanaa::decode_nqnx(raw, c, err)) { std::cerr << err << "\n"; return 2; }
            std::cout << "NQNX G1 container: schema=0x" << std::hex << c.schema_id << std::dec
                      << " kind=" << c.container_kind << " sections=" << c.sections.size()
                      << " bytes=" << raw.size() << "\n";
            return 0;
        }
    }

    if (cmd == "run" && argc >= 3) {
        std::string model_path = argv[2];
        std::vector<double> input;
        for (int i = 3; i + 1 < argc; ++i) {
            if (std::string(argv[i]) == "--input") input = parse_doubles(argv[++i]);
        }
        std::vector<double> out(65536);
        size_t out_len = 0;
        intptr_t rc = nanaa_run_nqnx_file(model_path.c_str(), input.data(), input.size(),
                                          out.data(), out.size(), &out_len);
        if (rc != NANAA_OK) {
            std::cerr << "nanaa run failed with status " << rc << "\n";
            return 2;
        }
        for (size_t i = 0; i < out_len; ++i) {
            if (i > 0) std::cout << ",";
            std::cout << out[i];
        }
        std::cout << "\n";
        return 0;
    }

    if (cmd == "generate" && argc >= 3) {
        std::string model_dir = argv[2];
        std::vector<int32_t> prompt;
        size_t steps = 4;
        for (int i = 3; i + 1 < argc; ++i) {
            std::string a = argv[i];
            if (a == "--tokens") prompt = parse_ints(argv[++i]);
            else if (a == "--steps") steps = static_cast<size_t>(std::stoul(argv[++i]));
        }
        std::vector<int32_t> out(steps);
        intptr_t rc = nanaa_generate_transformer(model_dir.c_str(), prompt.data(), prompt.size(),
                                                 steps, out.data(), out.size());
        if (rc != NANAA_OK) {
            std::cerr << "nanaa generate failed with status " << rc << "\n";
            return 2;
        }
        for (size_t i = 0; i < steps; ++i) {
            if (i > 0) std::cout << ",";
            std::cout << out[i];
        }
        std::cout << "\n";
        return 0;
    }

    if (cmd == "parse-nqonl" && argc >= 3) {
        std::vector<uint8_t> raw;
        std::string err;
        if (!nanaa::read_file_bytes(argv[2], raw, err)) { std::cerr << err << "\n"; return 2; }
        std::istringstream iss(std::string(raw.begin(), raw.end()));
        std::string line;
        size_t count = 0;
        while (std::getline(iss, line)) {
            if (line.empty()) continue;
            nanaa::NqValue v;
            if (!nanaa::parse_nqonl_record(line, v, err)) {
                std::cerr << "Line " << (count + 1) << ": " << err << "\n";
                return 2;
            }
            ++count;
        }
        std::cout << "Valid NQONL records: " << count << "\n";
        return 0;
    }

    if (cmd == "parse-nqsv" && argc >= 3) {
        std::vector<uint8_t> raw;
        std::string err;
        if (!nanaa::read_file_bytes(argv[2], raw, err)) { std::cerr << err << "\n"; return 2; }
        nanaa::NqsvTable tbl;
        if (!nanaa::parse_nqsv(std::string(raw.begin(), raw.end()), tbl, err)) {
            std::cerr << err << "\n";
            return 2;
        }
        std::cout << "Valid NQSV: " << tbl.columns.size() << " columns, " << tbl.rows.size() << " rows\n";
        return 0;
    }

    print_usage();
    return 1;
}
