#include "cppshogi.h"
#include "python_module.h"

#include <cstdio>
#include <deque>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>

TrainingData get_cache(size_t i);
void close_hcpe3_cache();
extern std::vector<TrainingData> trainingData;
extern std::deque<std::ifstream> cache_streams;

namespace {
const char* path = "hcpe3_cache_validation.cache";

void check(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

void write_cache(size_t num, const std::vector<size_t>& offsets, size_t bodySize) {
    close_hcpe3_cache();
    std::ofstream out(path, std::ios::binary);
    out.write(reinterpret_cast<const char*>(&num), sizeof(num));
    out.write(reinterpret_cast<const char*>(offsets.data()), offsets.size() * sizeof(size_t));
    const std::vector<char> body(bodySize, 0);
    out.write(body.data(), body.size());
    check(static_cast<bool>(out), "failed to write test fixture");
}

void expect_rejected() {
    bool rejected = false;
    try {
        __hcpe3_load_cache(path);
    }
    catch (const std::runtime_error&) {
        rejected = true;
    }
    check(rejected, "malformed cache was accepted");
    check(__hcpe3_get_cache_num() == 0, "rejected cache remained loaded");
}
}

int main() {
    try {
        const size_t dataBegin = 2 * sizeof(size_t);
        for (const size_t candidates : {size_t(0), size_t(1), size_t(MaxLegalMoves)}) {
            write_cache(1, {dataBegin}, sizeof(Hcpe3CacheBody) + candidates * sizeof(Hcpe3CacheCandidate));
            check(__hcpe3_load_cache(path) == 1, "valid cache was rejected");
            // The reader must accept the largest record that fits its buffer.
            check(get_cache(0).count == 0, "valid record was not read");
        }

        write_cache(0, {}, 0);
        check(__hcpe3_load_cache(path) == 0, "empty cache was rejected");

        write_cache(1, {dataBegin}, sizeof(Hcpe3CacheBody) + (MaxLegalMoves + 1) * sizeof(Hcpe3CacheCandidate));
        expect_rejected();
        write_cache(1, {dataBegin}, sizeof(Hcpe3CacheBody) - 1);
        expect_rejected();
        write_cache(1, {dataBegin}, sizeof(Hcpe3CacheBody) + 1);
        expect_rejected();
        write_cache(1, {0}, sizeof(Hcpe3CacheBody));
        expect_rejected();
        write_cache(1, {dataBegin + sizeof(Hcpe3CacheBody) + 1}, sizeof(Hcpe3CacheBody));
        expect_rejected();
        write_cache(2, {3 * sizeof(size_t) + 1, 3 * sizeof(size_t)}, 2 * sizeof(Hcpe3CacheBody));
        expect_rejected();
        write_cache(std::numeric_limits<size_t>::max(), {}, 0);
        expect_rejected();
        write_cache(1, {}, 0);
        expect_rejected();

        // Only the first and last records are checked at load time, so an
        // invalid record between them must be rejected when it is read,
        // including on a worker thread of the decoder.
        const size_t begin = 5 * sizeof(size_t);
        const size_t size = sizeof(Hcpe3CacheBody);
        write_cache(4, {begin, begin + size, begin + 2 * size + 1, begin + 3 * size}, 4 * size);
        check(__hcpe3_load_cache(path) == 4, "cache with valid ends was rejected");
        get_cache(0);
        get_cache(3);
        // A failed read must not prevent later reads on the same stream.
        cache_streams.front().setstate(std::ios::failbit);
        get_cache(0);
        for (const size_t i : {size_t(1), size_t(2), size_t(4)}) {
            bool rejected = false;
            try { get_cache(i); }
            catch (const std::runtime_error&) { rejected = true; }
            check(rejected, "invalid record was accepted");
        }
        for (const int threads : {1, 2, 4, 8}) {
            size_t index[]{1, 2, 1, 2};
            std::vector<features1_t> features1(4);
            std::vector<features2_t> features2(4);
            std::vector<float> probability(4 * 9 * 9 * MAX_MOVE_LABEL_NUM), result(4), value(4);
            bool rejected = false;
            try {
                __hcpe3_decode_with_value(4, (char*)index, (char*)features1.data(), (char*)features2.data(),
                    (char*)probability.data(), (char*)result.data(), (char*)value.data(), threads);
            }
            catch (const std::runtime_error&) { rejected = true; }
            check(rejected, "decoder did not report an invalid record");
        }

        // Streams opened after loading must refer to the same file even if
        // the current directory has changed.
        const auto re_eval = [](std::vector<size_t> index) {
            std::vector<float> values(index.size());
            __hcpe3_cache_re_eval(index.size(), (char*)index.data(), nullptr, (char*)values.data(), 0, 0, 0, 0, 1);
        };
        check(__hcpe3_load_cache(path) == 4, "cache with valid ends was rejected");
        const auto directory = std::filesystem::current_path();
        std::filesystem::current_path(directory.root_path());
        try { re_eval({0, 3, 0, 3}); }
        catch (...) {
            std::filesystem::current_path(directory);
            throw;
        }
        std::filesystem::current_path(directory);
        check(trainingData.size() == 4, "re-evaluated records are missing");

        // Only a worker thread fails here. The exception must reach the
        // caller without leaving partially processed data.
        bool rejected = false;
        try { re_eval({0, 1}); }
        catch (const std::runtime_error&) { rejected = true; }
        check(rejected && trainingData.size() == 4, "failed re-evaluation left incomplete data");
        trainingData.clear();

        close_hcpe3_cache();
        std::remove(path);
        std::cout << "All hcpe3 cache validation tests passed\n";
        return 0;
    }
    catch (const std::exception& e) {
        close_hcpe3_cache();
        std::remove(path);
        std::cerr << e.what() << '\n';
        return 1;
    }
}
