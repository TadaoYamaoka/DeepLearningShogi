#include <algorithm>
#include <cmath>
#include <cstdint>
#include <deque>
#include <filesystem>
#include <fstream>
#include <future>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <unordered_map>
#include <vector>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#endif
#include "cppshogi.h"

void init() {
    initTable();
    Position::initZobrist();
    HuffmanCodedPos::init();
}

// make result
inline float make_result(const uint8_t result, const Color color) {
    const GameResult gameResult = (GameResult)(result & 0x3);
    if (gameResult == Draw)
        return 0.5f;

    if ((color == Black && gameResult == BlackWin) ||
        (color == White && gameResult == WhiteWin)) {
        return 1.0f;
    }
    else {
        return 0.0f;
    }
}
template<typename T>
inline T is_sennichite(const uint8_t result) {
    return static_cast<T>(result & GAMERESULT_SENNICHITE ? 1 : 0);
}
template<typename T>
inline T is_nyugyoku(const uint8_t result) {
    return static_cast<T>(result & GAMERESULT_NYUGYOKU ? 1 : 0);
}

void __hcpe_decode_with_value(const size_t len, char* ndhcpe, char* ndfeatures1, char* ndfeatures2, char* ndmove, char* ndresult, char* ndvalue) {
    HuffmanCodedPosAndEval* hcpe = reinterpret_cast<HuffmanCodedPosAndEval*>(ndhcpe);
    features1_t* features1 = reinterpret_cast<features1_t*>(ndfeatures1);
    features2_t* features2 = reinterpret_cast<features2_t*>(ndfeatures2);
    int64_t* move = reinterpret_cast<int64_t*>(ndmove);
    float* result = reinterpret_cast<float*>(ndresult);
    float* value = reinterpret_cast<float*>(ndvalue);

    // set all zero
    std::fill_n((float*)features1, sizeof(features1_t) / sizeof(float) * len, 0.0f);
    std::fill_n((float*)features2, sizeof(features2_t) / sizeof(float) * len, 0.0f);

    Position position;
    for (size_t i = 0; i < len; i++, hcpe++, features1++, features2++, value++, move++, result++) {
        position.set(hcpe->hcp);

        // input features
        make_input_features(position, *features1, *features2);

        // move
        *move = make_move_label(hcpe->bestMove16, position.turn());

        // game result
        *result = make_result(hcpe->gameResult, position.turn());

        // eval
        *value = score_to_value((Score)hcpe->eval);
    }
}

void __hcpe2_decode_with_value(const size_t len, char* ndhcpe2, char* ndfeatures1, char* ndfeatures2, char* ndmove, char* ndresult, char* ndvalue, char* ndaux) {
    HuffmanCodedPosAndEval2* hcpe = reinterpret_cast<HuffmanCodedPosAndEval2*>(ndhcpe2);
    features1_t* features1 = reinterpret_cast<features1_t*>(ndfeatures1);
    features2_t* features2 = reinterpret_cast<features2_t*>(ndfeatures2);
    int64_t* move = reinterpret_cast<int64_t*>(ndmove);
    float* result = reinterpret_cast<float*>(ndresult);
    float* value = reinterpret_cast<float*>(ndvalue);
    auto aux = reinterpret_cast<float(*)[2]>(ndaux);

    // set all zero
    std::fill_n((float*)features1, sizeof(features1_t) / sizeof(float) * len, 0.0f);
    std::fill_n((float*)features2, sizeof(features2_t) / sizeof(float) * len, 0.0f);

    Position position;
    for (size_t i = 0; i < len; i++, hcpe++, features1++, features2++, value++, move++, result++, aux++) {
        position.set(hcpe->hcp);

        // input features
        make_input_features(position, *features1, *features2);

        // move
        *move = make_move_label(hcpe->bestMove16, position.turn());

        // game result
        *result = make_result(hcpe->result, position.turn());

        // eval
        *value = score_to_value((Score)hcpe->eval);

        // sennichite
        (*aux)[0] = is_sennichite<float>(hcpe->result);

        // nyugyoku
        (*aux)[1] = is_nyugyoku<float>(hcpe->result);
    }
}

std::vector<TrainingData> trainingData;
// 重複チェック用 局面に対応するtrainingDataのインデックスを保持
std::unordered_map<HuffmanCodedPos, unsigned int> duplicates;

std::ofstream hcpe3_cache_writer;
std::vector<size_t> hcpe3_cache_writer_pos;
size_t hcpe3_cache_writer_num = 0;
std::string hcpe3_cache_writer_path;

void __hcpe3_create_cache(const std::string& filepath) {
    std::ofstream ofs(filepath, std::ios::binary);
    if (!ofs) {
        throw std::runtime_error("failed to open output hcpe3 cache: " + filepath);
    }

    // インデックス部
    // 局面数
    const size_t num = trainingData.size();
    ofs.write((const char*)&num, sizeof(num));
    // 各局面の開始位置
    size_t pos = sizeof(num) + sizeof(pos) * num;
    for (const auto& hcpe3 : trainingData) {
        ofs.write((const char*)&pos, sizeof(pos));
        pos += sizeof(Hcpe3CacheBody) + sizeof(Hcpe3CacheCandidate) * hcpe3.candidates.size();
    }

    // ボディ部
    for (const auto& hcpe3 : trainingData) {
        Hcpe3CacheBody body{
            hcpe3.hcp,
            hcpe3.value,
            hcpe3.result,
            hcpe3.count
        };
        ofs.write((const char*)&body, sizeof(body));

        for (const auto kv : hcpe3.candidates) {
            Hcpe3CacheCandidate candidate{};
            candidate.move16 = kv.first;
            candidate.prob = kv.second;
            ofs.write((const char*)&candidate, sizeof(candidate));
        }
    }
    ofs.close();
    if (!ofs) {
        throw std::runtime_error("failed to write or close output hcpe3 cache: " + filepath);
    }

    // メモリ開放
    // trainingDataを開放してしまうため、キャッシュを作成した場合、データはキャッシュから読み込むこと
    trainingData.clear();
    trainingData.shrink_to_fit();
    duplicates.clear();
    std::unordered_map<HuffmanCodedPos, unsigned int>(duplicates).swap(duplicates);
}

// hcpe3キャッシュのストリーミング書き込みを開始する
void __hcpe3_cache_write_start(const std::string& filepath, const size_t num) {
    if (hcpe3_cache_writer.is_open()) {
        throw std::runtime_error("hcpe3 cache writer is already open");
    }
    if (!trainingData.empty()) {
        throw std::runtime_error("training data must be empty before starting hcpe3 cache writer");
    }

    hcpe3_cache_writer.open(filepath, std::ios::binary);
    if (!hcpe3_cache_writer) {
        throw std::runtime_error("failed to open output hcpe3 cache: " + filepath);
    }
    hcpe3_cache_writer_num = num;
    hcpe3_cache_writer_path = filepath;
    hcpe3_cache_writer_pos.clear();
    hcpe3_cache_writer_pos.reserve(num);

    hcpe3_cache_writer.write((const char*)&num, sizeof(num));
    hcpe3_cache_writer.seekp(sizeof(num) + sizeof(size_t) * num, std::ios_base::beg);
    if (!hcpe3_cache_writer) {
        throw std::runtime_error("failed to initialize output hcpe3 cache: " + filepath);
    }
}

// trainingDataをキャッシュへ追記し、次のバッチのために解放する
void __hcpe3_cache_write() {
    if (!hcpe3_cache_writer.is_open()) {
        throw std::runtime_error("hcpe3 cache writer is not open");
    }
    if (trainingData.size() > hcpe3_cache_writer_num - hcpe3_cache_writer_pos.size()) {
        throw std::runtime_error("too many positions for output hcpe3 cache: " + hcpe3_cache_writer_path);
    }

    for (const auto& hcpe3 : trainingData) {
        const auto pos = hcpe3_cache_writer.tellp();
        if (pos < 0) {
            throw std::runtime_error("failed to get output hcpe3 cache position: " + hcpe3_cache_writer_path);
        }
        hcpe3_cache_writer_pos.emplace_back(static_cast<size_t>(pos));

        Hcpe3CacheBody body{
            hcpe3.hcp,
            hcpe3.value,
            hcpe3.result,
            hcpe3.count
        };
        hcpe3_cache_writer.write((const char*)&body, sizeof(body));
        for (const auto kv : hcpe3.candidates) {
            Hcpe3CacheCandidate candidate{};
            candidate.move16 = kv.first;
            candidate.prob = kv.second;
            hcpe3_cache_writer.write((const char*)&candidate, sizeof(candidate));
        }
    }
    if (!hcpe3_cache_writer) {
        throw std::runtime_error("failed to write output hcpe3 cache: " + hcpe3_cache_writer_path);
    }

    // vectorの領域は次のバッチで再利用し、各局面の候補手だけを解放する
    trainingData.clear();
}

// インデックスを書き込み、hcpe3キャッシュを完成させる
void __hcpe3_cache_write_end() {
    if (!hcpe3_cache_writer.is_open()) {
        throw std::runtime_error("hcpe3 cache writer is not open");
    }
    if (!trainingData.empty()) {
        throw std::runtime_error("unwritten training data remains for output hcpe3 cache: " + hcpe3_cache_writer_path);
    }
    if (hcpe3_cache_writer_pos.size() != hcpe3_cache_writer_num) {
        throw std::runtime_error("unexpected position count for output hcpe3 cache: " + hcpe3_cache_writer_path);
    }

    hcpe3_cache_writer.seekp(sizeof(hcpe3_cache_writer_num), std::ios_base::beg);
    hcpe3_cache_writer.write(
        (const char*)hcpe3_cache_writer_pos.data(),
        sizeof(size_t) * hcpe3_cache_writer_pos.size()
    );
    hcpe3_cache_writer.close();
    if (!hcpe3_cache_writer) {
        throw std::runtime_error("failed to finalize output hcpe3 cache: " + hcpe3_cache_writer_path);
    }

    hcpe3_cache_writer_pos.clear();
    hcpe3_cache_writer_pos.shrink_to_fit();
    hcpe3_cache_writer_num = 0;
    hcpe3_cache_writer_path.clear();
    trainingData.shrink_to_fit();
}

// [0, len)を最大threads個に分割し、func(分割した番号, begin, end)を並列に実行する
// 例外は、すべてのタスクの終了を待ってから呼び出し元に送出する
template <typename Func>
void parallel_for(const size_t len, const size_t threads, const Func& func) {
    const size_t num = std::max<size_t>(1, std::min(len, threads));
    std::vector<std::future<void>> futures;
    futures.reserve(num - 1);
    for (size_t i = 1; i < num; i++) {
        futures.emplace_back(std::async(std::launch::async, [&func, len, num, i] { func(i, len * i / num, len * (i + 1) / num); }));
    }
    func(0, 0, len / num);
    for (auto& future : futures) {
        future.get();
    }
}

// hcpe3キャッシュ
// 毎回開き直さないよう、並列に読み込む数だけ開いたストリームを保持する
std::deque<std::ifstream> cache_streams;
// インデックスは巨大になるためメモリに保持せず、ファイルの先頭からインデックスの終わりまでをメモリマップする
// cache_index[0]は局面数、cache_index[i + 1]は局面iの開始位置
const size_t* cache_index = nullptr;
std::string cache_path;
size_t cache_num = 0;
size_t cache_file_size = 0;

// cache_pathのインデックスをメモリマップする
void map_cache_index() {
    const size_t size = sizeof(size_t) * (cache_num + 1);
#ifdef _WIN32
    const HANDLE file = CreateFileA(cache_path.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (file != INVALID_HANDLE_VALUE) {
        const HANDLE mapping = CreateFileMappingA(file, nullptr, PAGE_READONLY, 0, 0, nullptr);
        if (mapping) {
            cache_index = (const size_t*)MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, size);
            CloseHandle(mapping);
        }
        CloseHandle(file);
    }
#else
    const int fd = open(cache_path.c_str(), O_RDONLY);
    if (fd >= 0) {
        void* ptr = mmap(nullptr, size, PROT_READ, MAP_SHARED, fd, 0);
        if (ptr != MAP_FAILED) {
            cache_index = (const size_t*)ptr;
        }
        close(fd);
    }
#endif
    if (!cache_index) {
        throw std::runtime_error("failed to map hcpe3 cache index: " + cache_path);
    }
}

void unmap_cache_index() {
    if (cache_index) {
#ifdef _WIN32
        UnmapViewOfFile(cache_index);
#else
        munmap((void*)cache_index, sizeof(size_t) * (cache_num + 1));
#endif
        cache_index = nullptr;
    }
}

void close_hcpe3_cache() {
    unmap_cache_index();
    cache_streams.clear();
    cache_path.clear();
    cache_num = 0;
    cache_file_size = 0;
}

// ストリームが少なくともnum個になるまで開く
void open_cache_streams(const size_t num) {
    while (cache_streams.size() < num) {
        auto& ifs = cache_streams.emplace_back();
        // ランダムアクセスで余分に読み込まないよう、バッファを無効化する
        // libstdc++はopen前、MSVCはopen後の指定のみ有効なため、両方で指定する
        ifs.rdbuf()->pubsetbuf(nullptr, 0);
        ifs.open(cache_path, std::ios::binary);
        ifs.rdbuf()->pubsetbuf(nullptr, 0);
        if (!ifs) {
            cache_streams.pop_back();
            throw std::runtime_error("failed to open hcpe3 cache: " + cache_path);
        }
    }
}

struct Hcpe3CacheBuf {
    Hcpe3CacheBody body;
    Hcpe3CacheCandidate candidates[MaxLegalMoves];
};

// 局面iをbufに読み込み、候補手の数を返す
// 同じifsを複数のスレッドから同時に使用しないこと
size_t read_cache(std::ifstream& ifs, const size_t i, Hcpe3CacheBuf& buf) {
    if (i >= cache_num) {
        throw std::runtime_error("hcpe3 cache index out of range: " + cache_path);
    }

    // 開始位置と、次の局面の開始位置(最後の局面はファイルの終端)
    const size_t pos = cache_index[i + 1];
    const size_t next_pos = i + 1 < cache_num ? cache_index[i + 2] : cache_file_size;
    if (pos < sizeof(size_t) * (cache_num + 1) || pos > next_pos || next_pos > cache_file_size) {
        throw std::runtime_error("invalid hcpe3 cache index order: " + cache_path);
    }

    const size_t size = next_pos - pos;
    if (size < sizeof(Hcpe3CacheBody)
        || size > sizeof(Hcpe3CacheBody) + sizeof(Hcpe3CacheCandidate) * MaxLegalMoves
        || (size - sizeof(Hcpe3CacheBody)) % sizeof(Hcpe3CacheCandidate) != 0) {
        throw std::runtime_error("invalid hcpe3 cache record size: " + cache_path);
    }
    ifs.clear(); // 前回の読み込みが失敗していても読み込めるようにする
    ifs.seekg(pos, std::ios_base::beg);
    if (!ifs.read((char*)&buf, size)) {
        throw std::runtime_error("failed to read hcpe3 cache body: " + cache_path);
    }
    return (size - sizeof(Hcpe3CacheBody)) / sizeof(Hcpe3CacheCandidate);
}

TrainingData get_cache(std::ifstream& ifs, const size_t i) {
    Hcpe3CacheBuf buf;
    const size_t candidateNum = read_cache(ifs, i, buf);
    return TrainingData(buf.body, buf.candidates, candidateNum);
}

TrainingData get_cache(const size_t i) {
    return get_cache(cache_streams.front(), i);
}

size_t __hcpe3_load_cache(const std::string& filepath) {
    close_hcpe3_cache();
    try {
        // ストリームを後から追加で開くため、カレントディレクトリの変更に影響されない絶対パスで保持する
        cache_path = std::filesystem::absolute(filepath).string();
        open_cache_streams(1);
        auto& ifs = cache_streams.front();

        size_t num = 0;
        if (!ifs.read((char*)&num, sizeof(num))) {
            throw std::runtime_error("failed to read hcpe3 cache header: " + filepath);
        }
        ifs.seekg(0, std::ios_base::end);
        const auto endPos = ifs.tellg();
        if (endPos < 0) {
            throw std::runtime_error("failed to get hcpe3 cache size: " + filepath);
        }
        cache_file_size = static_cast<size_t>(endPos);
        if (num > (cache_file_size - sizeof(num)) / sizeof(size_t)) {
            throw std::runtime_error("invalid hcpe3 cache index size: " + filepath);
        }
        cache_num = num;
        map_cache_index();

        // 途中で切れたファイルなどを検出するため、最初と最後の局面を検証する
        // その他の局面は、読み込み時に検証する
        if (num > 0) {
            get_cache(0);
            get_cache(num - 1);
        }
    }
    catch (...) {
        close_hcpe3_cache();
        throw;
    }
    return cache_num;
}

size_t __hcpe3_get_cache_num() {
    return cache_num;
}

// hcpe形式の指し手をone-hotの方策として読み込む
size_t load_hcpe(const std::string& filepath, std::ifstream& ifs, bool use_average, const double eval_scale, size_t& len) {
    for (int p = 0; ifs; ++p) {
        HuffmanCodedPosAndEval hcpe;
        ifs.read((char*)&hcpe, sizeof(HuffmanCodedPosAndEval));
        if (ifs.eof()) {
            break;
        }

        const float value = score_to_value((Score)(hcpe.eval * eval_scale));
        if (use_average) {
            auto ret = duplicates.emplace(hcpe.hcp, trainingData.size());
            if (ret.second) {
                auto& data = trainingData.emplace_back(
                    hcpe.hcp,
                    value,
                    make_result(hcpe.gameResult, hcpe.hcp.color())
                );
                data.candidates[hcpe.bestMove16] = 1;
            }
            else {
                // 重複データの場合、加算する(hcpe3_decode_with_valueで平均にする)
                auto& data = trainingData[ret.first->second];
                data.value += value;
                data.result += make_result(hcpe.gameResult, hcpe.hcp.color());
                data.candidates[hcpe.bestMove16] += 1;
                data.count++;
            }
        }
        else {
            auto& data = trainingData.emplace_back(
                hcpe.hcp,
                value,
                make_result(hcpe.gameResult, hcpe.hcp.color())
            );
            data.candidates[hcpe.bestMove16] = 1;
        }
        ++len;
    }

    return trainingData.size();
}

template <bool add>
inline void visits_to_proberbility(TrainingData& data, const std::vector<MoveVisits>& candidates, const double temperature) {
    if (candidates.size() == 1) {
        // one-hot
        const auto& moveVisits = candidates[0];
        if constexpr (add)
            data.candidates[moveVisits.move16] += 1.0f;
        else
            data.candidates[moveVisits.move16] = 1.0f;
    }
    else if (temperature == 0) {
        // greedy
        const auto itr = std::max_element(candidates.begin(), candidates.end(), [](const MoveVisits& a, const MoveVisits& b) { return a.visitNum < b.visitNum; });
        const MoveVisits& moveVisits = *itr;
        if constexpr (add)
            data.candidates[moveVisits.move16] += 1.0f;
        else
            data.candidates[moveVisits.move16] = 1.0f;
    }
    else if (temperature == 1) {
        const float sum_visitNum = (float)std::accumulate(candidates.begin(), candidates.end(), 0, [](int acc, const MoveVisits& move_visits) { return acc + move_visits.visitNum; });
        for (const auto& moveVisits : candidates) {
            const float proberbility = (float)moveVisits.visitNum / sum_visitNum;
            if constexpr (add)
                data.candidates[moveVisits.move16] += proberbility;
            else
                data.candidates[moveVisits.move16] = proberbility;
        }
    }
    else {
        double exponentiated_visits[593];
        double sum = 0;
        for (size_t i = 0; i < candidates.size(); i++) {
            const auto& moveVisits = candidates[i];
            const auto new_visits = std::pow(moveVisits.visitNum, 1.0 / temperature);
            exponentiated_visits[i] = new_visits;
            sum += new_visits;
        }
        for (size_t i = 0; i < candidates.size(); i++) {
            const auto& moveVisits = candidates[i];
            const float proberbility = (float)(exponentiated_visits[i] / sum);
            if constexpr (add)
                data.candidates[moveVisits.move16] += proberbility;
            else
                data.candidates[moveVisits.move16] = proberbility;
        }
    }
}

// フォーマット自動判別
bool is_hcpe(std::ifstream& ifs) {
    const auto fileSize = ifs.tellg();
    if (fileSize >= static_cast<std::streamoff>(sizeof(HuffmanCodedPosAndEval))
        && fileSize % sizeof(HuffmanCodedPosAndEval) == 0) {
        // 最後のデータがhcpeであるかで判別
        ifs.seekg(-sizeof(HuffmanCodedPosAndEval), std::ios_base::end);
        HuffmanCodedPosAndEval hcpe;
        if (ifs.read((char*)&hcpe, sizeof(HuffmanCodedPosAndEval))
            && hcpe.hcp.isOK() && hcpe.bestMove16 >= 1 && hcpe.bestMove16 <= 26703) {
            return true;
        }
    }
    ifs.clear();
    return false;
}

// hcpe3形式のデータを読み込み、ランダムアクセス可能なように加工し、trainingDataに保存する
// 複数回呼ぶことで、複数ファイルの読み込みが可能
size_t __load_hcpe3(const std::string& filepath, bool use_average, double a, double temperature, size_t& len) {
    std::ifstream ifs(filepath, std::ifstream::binary | std::ios::ate);
    if (!ifs) return trainingData.size();

    const double eval_scale = a == 0 ? 1 : 756.0864962951762 / a;

    // フォーマット自動判別
    // hcpeの場合は、指し手をone-hotの方策として読み込む
    if (is_hcpe(ifs)) {
        ifs.seekg(std::ios_base::beg);
        return load_hcpe(filepath, ifs, use_average, eval_scale, len);
    }
    ifs.seekg(std::ios_base::beg);

    std::vector<MoveVisits> candidates;

    for (int p = 0; ifs; ++p) {
        const auto read_error = [&](const char* part) {
            throw std::runtime_error("failed to read hcpe3 " + std::string(part)
                + " at " + filepath + "(" + std::to_string(p) + ")");
        };
        HuffmanCodedPosAndEval3 hcpe3;
        if (!ifs.read((char*)&hcpe3, sizeof(hcpe3)) || hcpe3.moveNum > 513) {
            if (ifs.eof() && ifs.gcount() == 0) {
                break;
            }
            read_error("header (incomplete or invalid move count)");
        }

        // 開始局面
        Position pos;
        if (!pos.set(hcpe3.hcp)) {
            std::stringstream ss("INCORRECT_HUFFMAN_CODE at ");
            ss << filepath << "(" << p << ")";
            throw std::runtime_error(ss.str());
        }
        StateListPtr states{ new std::deque<StateInfo>(1) };

        for (int i = 0; i < hcpe3.moveNum; ++i) {
            MoveInfo moveInfo;
            if (!ifs.read((char*)&moveInfo, sizeof(moveInfo)) || moveInfo.candidateNum > 593) {
                read_error("move info (incomplete or invalid candidate count)");
            }

            const Move move = move16toMove((Move)moveInfo.selectedMove16, pos);

            // candidateNum==0の手は読み飛ばす
            if (moveInfo.candidateNum > 0) {
                candidates.resize(moveInfo.candidateNum);
                if (!ifs.read((char*)candidates.data(), sizeof(MoveVisits) * moveInfo.candidateNum)) {
                    read_error("candidates");
                }

                // 繰り返しと優越/劣等局面になる手は除く
                const auto draw = pos.moveIsDraw(move, 16);
                if (draw != RepetitionDraw && draw != RepetitionSuperior && draw != RepetitionInferior) {
                    const auto hcp = pos.toHuffmanCodedPos();
                    const float value = score_to_value((Score)(moveInfo.eval * eval_scale));
                    if (use_average) {
                        auto ret = duplicates.emplace(hcp, trainingData.size());
                        if (ret.second) {
                            auto& data = trainingData.emplace_back(
                                hcp,
                                value,
                                make_result(hcpe3.result, pos.turn())
                            );
                            visits_to_proberbility<false>(data, candidates, temperature);
                        }
                        else {
                            // 重複データの場合、加算する(hcpe3_decode_with_valueで平均にする)
                            auto& data = trainingData[ret.first->second];
                            data.value += value;
                            data.result += make_result(hcpe3.result, pos.turn());
                            visits_to_proberbility<true>(data, candidates, temperature);
                            data.count++;

                        }
                    }
                    else {
                        auto& data = trainingData.emplace_back(
                            hcp,
                            value,
                            make_result(hcpe3.result, pos.turn())
                        );
                        visits_to_proberbility<false>(data, candidates, temperature);
                    }
                    ++len;
                }
            }

            pos.doMove(move, states->emplace_back(StateInfo()));
        }
    }

    return trainingData.size();
}

size_t __hcpe3_patch_with_hcpe(const std::string& filepath, size_t& add_len) {
    std::ifstream ifs(filepath, std::ifstream::binary);
    std::vector<HuffmanCodedPosAndEval> patches;
    std::unordered_map<HuffmanCodedPos, std::vector<size_t>> patch_indices;
    HuffmanCodedPosAndEval hcpe;
    while (ifs.read(reinterpret_cast<char*>(&hcpe), sizeof(hcpe))) {
        patches.emplace_back(hcpe);
        patch_indices.try_emplace(hcpe.hcp);
    }
    if (patches.empty()) return 0;

    // パッチ対象の局面だけ索引を作成し、重複局面もすべて更新する。
    for (size_t i = 0; i < trainingData.size(); ++i) {
        auto it = patch_indices.find(trainingData[i].hcp);
        if (it != patch_indices.end()) {
            it->second.emplace_back(i);
        }
    }

    for (const auto& hcpe : patches) {
        auto& indices = patch_indices.at(hcpe.hcp);
        if (indices.empty()) {
            indices.emplace_back(trainingData.size());
            trainingData.emplace_back().hcp = hcpe.hcp;
            ++add_len;
        }

        const float value = score_to_value((Score)hcpe.eval);
        const float result = make_result(hcpe.gameResult, hcpe.hcp.color());
        for (const size_t index : indices) {
            auto& data = trainingData[index];
            data.count = 1;
            data.value = value;
            data.result = result;
            data.candidates.clear();
            data.candidates[hcpe.bestMove16] = 1;
        }
    }
    return patches.size();
}

// load_hcpe3で読み込み済みのtrainingDataから、インデックスを使用してサンプリングする
// 重複データは平均化する
void __hcpe3_decode_with_value(const size_t len, char* ndindex, char* ndfeatures1, char* ndfeatures2, char* ndprobability, char* ndresult, char* ndvalue, int decode_threads) {
    size_t* index = reinterpret_cast<size_t*>(ndindex);
    features1_t* features1 = reinterpret_cast<features1_t*>(ndfeatures1);
    features2_t* features2 = reinterpret_cast<features2_t*>(ndfeatures2);
    auto probability = reinterpret_cast<float(*)[9 * 9 * MAX_MOVE_LABEL_NUM]>(ndprobability);
    float* result = reinterpret_cast<float*>(ndresult);
    float* value = reinterpret_cast<float*>(ndvalue);

    const bool use_cache = !cache_streams.empty();
    const size_t dataSize = use_cache ? __hcpe3_get_cache_num() : trainingData.size();
    for (size_t i = 0; i < len; i++) {
        if (index[i] >= dataSize) {
            throw std::runtime_error("hcpe3 decode index out of range");
        }
    }

    // set all zero
    std::fill_n((float*)features1, sizeof(features1_t) / sizeof(float) * len, 0.0f);
    std::fill_n((float*)features2, sizeof(features2_t) / sizeof(float) * len, 0.0f);
    std::fill_n((float*)probability, 9 * 9 * MAX_MOVE_LABEL_NUM * len, 0.0f);

    const size_t threads = std::max(1, decode_threads);
    if (use_cache) {
        open_cache_streams(std::min(len, threads));
    }
    // for_each_candidateは、候補手ごとに引数の関数(move16, prob)を呼び出す
    const auto decode = [&](const size_t i, const auto& hcpe3, const auto& for_each_candidate) {
        Position position;
        position.set(hcpe3.hcp);

        // input features
        make_input_features(position, features1[i], features2[i]);

        // move probability
        for_each_candidate([&](const u16 move16, const float prob) {
            const auto label = make_move_label(move16, position.turn());
            assert(label < 9 * 9 * MAX_MOVE_LABEL_NUM);
            probability[i][label] = prob / hcpe3.count;
        });

        // game result
        result[i] = hcpe3.result / hcpe3.count;

        // eval
        value[i] = hcpe3.value / hcpe3.count;
    };

    parallel_for(len, threads, [&](const size_t task, const size_t begin, const size_t end) {
        for (size_t i = begin; i < end; i++) {
            if (use_cache) {
                // 候補手は走査するだけなので、TrainingData(unordered_map)に変換しない
                Hcpe3CacheBuf buf;
                const size_t candidateNum = read_cache(cache_streams[task], index[i], buf);
                decode(i, buf.body, [&](const auto& func) {
                    // 重複がある場合に、TrainingDataと同じく先頭を優先するため、逆順に処理する
                    for (size_t j = candidateNum; j > 0; j--) {
                        func(buf.candidates[j - 1].move16, buf.candidates[j - 1].prob);
                    }
                });
            }
            else {
                const auto& hcpe3 = trainingData[index[i]];
                decode(i, hcpe3, [&](const auto& func) {
                    for (const auto& kv : hcpe3.candidates) {
                        func(kv.first, kv.second);
                    }
                });
            }
        }
    });
}

// load_hcpe3で読み込み済みのtrainingDataから、インデックスを指定してhcpeを取り出す
void __hcpe3_get_hcpe(const size_t index, char* ndhcpe) {
    HuffmanCodedPosAndEval* hcpe = reinterpret_cast<HuffmanCodedPosAndEval*>(ndhcpe);

    std::optional<TrainingData> cached;
    const auto& hcpe3 = !cache_streams.empty() ? cached.emplace(get_cache(index)) : trainingData[index];

    hcpe->hcp = hcpe3.hcp;
    float max_prob = FLT_MIN;
    for (const auto kv : hcpe3.candidates) {
        const auto& move16 = kv.first;
        const auto& prob = kv.second;
        if (prob > max_prob) {
            hcpe->bestMove16 = move16;
            max_prob = prob;
        }
    }
    hcpe->eval = value_to_hcpe_eval(static_cast<double>(hcpe3.value) / hcpe3.count, 756.0);
    const auto result = (hcpe3.result / hcpe3.count);
    if (result < 0.5f) {
        hcpe->gameResult = hcpe3.hcp.color() == Black ? WhiteWin : BlackWin;
    }
    else if (result > 0.5f) {
        hcpe->gameResult = hcpe3.hcp.color() == Black ? BlackWin : WhiteWin;
    }
    else {
        hcpe->gameResult = Draw;
    }
}

// evalの補正用データ準備
std::vector<int> eval;
std::vector<float> result;
size_t __load_evalfix(const std::string& filepath) {
    eval.clear();
    result.clear();

    std::ifstream ifs(filepath, std::ifstream::binary | std::ios::ate);
    if (!ifs) return 0;

    // フォーマット自動判別
    bool hcpe3 = !is_hcpe(ifs);
    ifs.seekg(std::ios_base::beg);

    if (hcpe3) {
        for (int p = 0; ifs; ++p) {
            HuffmanCodedPosAndEval3 hcpe3;
            ifs.read((char*)&hcpe3, sizeof(HuffmanCodedPosAndEval3));
            if (ifs.eof()) {
                break;
            }
            assert(hcpe3.moveNum <= 513);

            // 開始局面
            Position pos;
            if (!pos.set(hcpe3.hcp)) {
                std::stringstream ss("INCORRECT_HUFFMAN_CODE at ");
                ss << filepath << "(" << p << ")";
                throw std::runtime_error(ss.str());
            }
            StateListPtr states{ new std::deque<StateInfo>(1) };

            for (int i = 0; i < hcpe3.moveNum; ++i) {
                MoveInfo moveInfo;
                ifs.read((char*)&moveInfo, sizeof(MoveInfo));
                assert(moveInfo.candidateNum <= 593);

                assert(moveInfo.selectedMove16 <= 0x7fff);
                const Move move = move16toMove((Move)moveInfo.selectedMove16, pos);

                // candidateNum==0の手は読み飛ばす
                if (moveInfo.candidateNum > 0) {
                    ifs.seekg(sizeof(MoveVisits) * moveInfo.candidateNum, std::ios_base::cur);
                    // 詰みと繰り返しと優越/劣等局面になる手は除く
                    const auto draw = pos.moveIsDraw(move, 16);
                    if (std::abs(moveInfo.eval) < 30000 && draw != RepetitionDraw && draw != RepetitionSuperior && draw != RepetitionInferior) {
                        eval.emplace_back(moveInfo.eval);
                        result.emplace_back(make_result(hcpe3.result, pos.turn()));
                    }
                }

                pos.doMove(move, states->emplace_back(StateInfo()));
            }
        }
    }
    else {
        // hcpeフォーマット
        for (int p = 0; ifs; ++p) {
            HuffmanCodedPosAndEval hcpe;
            ifs.read((char*)&hcpe, sizeof(HuffmanCodedPosAndEval));
            if (ifs.eof()) {
                break;
            }

            // 詰みは除く
            if (std::abs(hcpe.eval) < 30000) {
                eval.emplace_back(hcpe.eval);
                result.emplace_back(make_result(hcpe.gameResult, hcpe.hcp.color()));
            }
        }
    }

    return result.size();
}

void __hcpe3_prepare_evalfix(char* ndeval, char* ndresult) {
    std::copy(eval.begin(), eval.end(), reinterpret_cast<int*>(ndeval));
    std::copy(result.begin(), result.end(), reinterpret_cast<float*>(ndresult));
}

// hcpe3キャッシュを局面の重複を処理せずに連結する
void __hcpe3_concat_cache(const std::vector<std::string>& files, const std::string& out) {
    if (files.empty()) {
        throw std::invalid_argument("no input hcpe3 cache files");
    }

    size_t num_out = 0;
    for (const auto& filepath : files) {
        std::ifstream ifs(filepath, std::ios::binary);
        if (!ifs) {
            throw std::runtime_error("failed to open hcpe3 cache: " + filepath);
        }

        size_t num = 0;
        if (!ifs.read((char*)&num, sizeof(num))) {
            throw std::runtime_error("failed to read hcpe3 cache header: " + filepath);
        }
        if (num > std::numeric_limits<size_t>::max() - num_out) {
            throw std::runtime_error("too many positions in hcpe3 caches");
        }
        num_out += num;
    }
    if (num_out > (std::numeric_limits<size_t>::max() - sizeof(num_out)) / sizeof(size_t)) {
        throw std::runtime_error("hcpe3 cache index is too large");
    }

    std::ofstream ofs(out, std::ios::binary);
    if (!ofs) {
        throw std::runtime_error("failed to open output hcpe3 cache: " + out);
    }
    const size_t body_begin = sizeof(num_out) + sizeof(size_t) * num_out;
    ofs.write((const char*)&num_out, sizeof(num_out));
    ofs.seekp(body_begin, std::ios_base::beg);
    if (!ofs) {
        throw std::runtime_error("failed to initialize output hcpe3 cache: " + out);
    }

    size_t out_index_pos = sizeof(num_out);
    std::vector<char> buffer(1024 * 1024);
    for (const auto& filepath : files) {
        std::ifstream ifs(filepath, std::ios::binary);
        if (!ifs) {
            throw std::runtime_error("failed to open hcpe3 cache: " + filepath);
        }
        ifs.seekg(0, std::ios_base::end);
        const auto end_pos = ifs.tellg();
        if (end_pos < 0) {
            throw std::runtime_error("failed to get hcpe3 cache size: " + filepath);
        }
        const size_t file_size = static_cast<size_t>(end_pos);
        ifs.seekg(0, std::ios_base::beg);

        size_t num = 0;
        if (!ifs.read((char*)&num, sizeof(num))) {
            throw std::runtime_error("failed to read hcpe3 cache header: " + filepath);
        }
        if (file_size < sizeof(num) || num > (file_size - sizeof(num)) / sizeof(size_t)) {
            throw std::runtime_error("invalid hcpe3 cache index size: " + filepath);
        }

        const size_t data_begin = sizeof(num) + sizeof(size_t) * num;
        std::vector<size_t> cache_pos(num + 1);
        if (!ifs.read((char*)cache_pos.data(), sizeof(size_t) * num)) {
            throw std::runtime_error("failed to read hcpe3 cache index: " + filepath);
        }
        cache_pos[num] = file_size;
        if (num == 0) {
            if (file_size != data_begin) {
                throw std::runtime_error("invalid empty hcpe3 cache: " + filepath);
            }
            continue;
        }
        for (size_t i = 0; i < num; ++i) {
            if (cache_pos[i] < data_begin || cache_pos[i] > cache_pos[i + 1]
                || cache_pos[i + 1] > file_size) {
                throw std::runtime_error("invalid hcpe3 cache index: " + filepath);
            }
            const size_t record_size = cache_pos[i + 1] - cache_pos[i];
            if (record_size < sizeof(Hcpe3CacheBody)
                || (record_size - sizeof(Hcpe3CacheBody)) % sizeof(Hcpe3CacheCandidate) != 0) {
                throw std::runtime_error("invalid hcpe3 cache record size: " + filepath);
            }
        }

        const size_t input_body_begin = cache_pos[0];
        const auto out_body_pos_raw = ofs.tellp();
        if (out_body_pos_raw < 0) {
            throw std::runtime_error("failed to get output hcpe3 cache position: " + out);
        }
        const size_t out_body_pos = static_cast<size_t>(out_body_pos_raw);
        for (size_t i = 0; i < num; ++i) {
            const size_t relative_pos = cache_pos[i] - input_body_begin;
            if (relative_pos > std::numeric_limits<size_t>::max() - out_body_pos) {
                throw std::runtime_error("output hcpe3 cache is too large: " + out);
            }
            cache_pos[i] = out_body_pos + relative_pos;
        }

        ofs.seekp(out_index_pos, std::ios_base::beg);
        ofs.write((const char*)cache_pos.data(), sizeof(size_t) * num);
        out_index_pos += sizeof(size_t) * num;
        ofs.seekp(out_body_pos, std::ios_base::beg);

        ifs.seekg(input_body_begin, std::ios_base::beg);
        size_t remaining = file_size - input_body_begin;
        while (remaining > 0) {
            const size_t size = std::min(remaining, buffer.size());
            if (!ifs.read(buffer.data(), size)) {
                throw std::runtime_error("failed to read hcpe3 cache body: " + filepath);
            }
            ofs.write(buffer.data(), size);
            if (!ofs) {
                throw std::runtime_error("failed to write output hcpe3 cache: " + out);
            }
            remaining -= size;
        }
    }

    if (out_index_pos != body_begin) {
        throw std::runtime_error("unexpected output hcpe3 cache index size: " + out);
    }
    ofs.close();
    if (!ofs) {
        throw std::runtime_error("failed to finalize output hcpe3 cache: " + out);
    }
}

// 2つのhcpe3キャッシュをマージする
void __hcpe3_merge_cache(const std::string& file1, const std::string& file2, const std::string& out) {
    // file2のhcpをキーとした辞書を作成
    std::ifstream cache2(file2, std::ios::binary);
    size_t num2;
    cache2.read((char*)&num2, sizeof(num2));
    std::vector<size_t> cache2_pos(num2 + 1);
    cache2.read((char*)cache2_pos.data(), sizeof(size_t) * num2);
    cache2.seekg(0, std::ios_base::end);
    cache2_pos[num2] = cache2.tellg();

    std::unordered_map<HuffmanCodedPos, std::pair<size_t, size_t>> cache2_map;
    for (size_t i = 0; i < num2; ++i) {
        auto pos = cache2_pos[i];
        cache2.seekg(pos, std::ios_base::beg);
        HuffmanCodedPos hcp;
        cache2.read((char*)&hcp, sizeof(HuffmanCodedPos));
        cache2_map[hcp] = std::make_pair(pos, cache2_pos[i + 1]);
    }

    // file1のインデックス読み込み
    std::ifstream cache1(file1, std::ios::binary);
    size_t num1;
    cache1.read((char*)&num1, sizeof(num1));
    std::vector<size_t> cache1_pos(num1 + 1);
    cache1.read((char*)cache1_pos.data(), sizeof(size_t) * num1);
    cache1.seekg(0, std::ios_base::end);
    cache1_pos[num1] = cache1.tellg();

    // 重複しない局面数をカウントしてインデックスのサイズを計算
    size_t num_out = num2;
    for (size_t i = 0; i < num1; ++i) {
        auto pos = cache1_pos[i];
        cache1.seekg(pos, std::ios_base::beg);
        HuffmanCodedPos hcp;
        cache1.read((char*)&hcp, sizeof(HuffmanCodedPos));
        // file2に存在するか
        if (cache2_map.find(hcp) == cache2_map.end()) {
            num_out++;
        }
    }

    std::cout << "file1 position num = " << num1 << std::endl;
    std::cout << "file2 position num = " << num2 << std::endl;

    std::ofstream ofs(out, std::ios::binary);

    // インデックスの領域をシーク
    ofs.seekp(sizeof(num_out) + sizeof(size_t) * num_out, std::ios_base::beg);

    std::vector<size_t> out_pos;
    out_pos.reserve(num_out);

    struct Hcpe3CacheBuf {
        Hcpe3CacheBody body;
        Hcpe3CacheCandidate candidates[MaxLegalMoves];
    };

    // file1をシーケンシャルに処理
    for (size_t i = 0; i < num1; ++i) {
        auto pos1 = cache1_pos[i];
        const size_t candidate_num1 = ((cache1_pos[i + 1] - pos1) - sizeof(Hcpe3CacheBody)) / sizeof(Hcpe3CacheCandidate);
        Hcpe3CacheBuf buf1;
        cache1.seekg(pos1, std::ios_base::beg);
        cache1.read((char*)&buf1, sizeof(Hcpe3CacheBody) + sizeof(Hcpe3CacheCandidate) * candidate_num1);

        out_pos.emplace_back(ofs.tellp());

        auto itr = cache2_map.find(buf1.body.hcp);
        if (itr == cache2_map.end()) {
            // file2の辞書に局面が存在しない場合、そのまま出力
            ofs.write((char*)&buf1, sizeof(Hcpe3CacheBody) + sizeof(Hcpe3CacheCandidate) * candidate_num1);
        }
        else {
            // file2の辞書に局面が存在する場合マージ
            auto pos2 = itr->second.first;
            const size_t candidate_num2 = ((itr->second.second - pos2) - sizeof(Hcpe3CacheBody)) / sizeof(Hcpe3CacheCandidate);
            Hcpe3CacheBuf buf2;
            cache2.seekg(pos2, std::ios_base::beg);
            cache2.read((char*)&buf2, sizeof(Hcpe3CacheBody) + sizeof(Hcpe3CacheCandidate) * candidate_num2);

            buf1.body.value += buf2.body.value;
            buf1.body.result += buf2.body.result;
            buf1.body.count += buf2.body.count;

            std::unordered_map<u16, float> candidate_map;
            for (size_t j = 0; j < candidate_num1; ++j) {
                candidate_map[buf1.candidates[j].move16] = buf1.candidates[j].prob;
            }
            for (size_t j = 0; j < candidate_num2; ++j) {
                auto ret = candidate_map.try_emplace(buf2.candidates[j].move16, buf2.candidates[j].prob);
                if (!ret.second) {
                    ret.first->second += buf2.candidates[j].prob;
                }
            }
            size_t candidate_i = 0;
            for (const auto& kv : candidate_map) {
                buf1.candidates[candidate_i].move16 = kv.first;
                buf1.candidates[candidate_i].prob = kv.second;
                candidate_i++;
            }

            // 出力
            ofs.write((char*)&buf1, sizeof(Hcpe3CacheBody) + sizeof(Hcpe3CacheCandidate) * candidate_i);

            // 辞書から削除
            cache2_map.erase(itr);
        }
    }

    // 未出力のfile2の局面を出力
    for (const auto& kv : cache2_map) {
        out_pos.emplace_back(ofs.tellp());

        auto pos2 = kv.second.first;
        const size_t candidate_num2 = ((kv.second.second - pos2) - sizeof(Hcpe3CacheBody)) / sizeof(Hcpe3CacheCandidate);
        Hcpe3CacheBuf buf2;
        cache2.seekg(pos2, std::ios_base::beg);
        cache2.read((char*)&buf2, sizeof(Hcpe3CacheBody) + sizeof(Hcpe3CacheCandidate) * candidate_num2);

        ofs.write((char*)&buf2, sizeof(Hcpe3CacheBody) + sizeof(Hcpe3CacheCandidate) * candidate_num2);
    }
    assert(out_pos.size() == num_out);

    // インデックスの出力
    ofs.seekp(0, std::ios_base::beg);
    ofs.write((char*)&num_out, sizeof(num_out));
    ofs.write((char*)out_pos.data(), sizeof(size_t) * num_out);

    assert(ofs.tellp() == out_pos[0]);

    std::cout << "out position num = " << num_out << std::endl;
}

// hcpe3キャッシュを指定数に分割する
void __hcpe3_split_cache(const std::string& file, const std::string& out, const size_t num_split) {
    if (num_split == 0) {
        throw std::invalid_argument("num_split must be greater than zero");
    }

    std::ifstream cache(file, std::ios::binary);
    if (!cache) {
        throw std::runtime_error("failed to open hcpe3 cache: " + file);
    }

    cache.seekg(0, std::ios_base::end);
    const auto end_pos = cache.tellg();
    if (end_pos < 0) {
        throw std::runtime_error("failed to get hcpe3 cache size: " + file);
    }
    const size_t file_size = static_cast<size_t>(end_pos);
    cache.seekg(0, std::ios_base::beg);

    size_t num = 0;
    if (!cache.read((char*)&num, sizeof(num))) {
        throw std::runtime_error("failed to read hcpe3 cache header: " + file);
    }
    if (num > (file_size - std::min(file_size, sizeof(num))) / sizeof(size_t)) {
        throw std::runtime_error("invalid hcpe3 cache index size: " + file);
    }

    std::vector<size_t> cache_pos(num + 1);
    if (!cache.read((char*)cache_pos.data(), sizeof(size_t) * num)) {
        throw std::runtime_error("failed to read hcpe3 cache index: " + file);
    }
    cache_pos[num] = file_size;

    const size_t data_begin = sizeof(num) + sizeof(size_t) * num;
    for (size_t i = 0; i < num; ++i) {
        if (cache_pos[i] < data_begin || cache_pos[i] > cache_pos[i + 1] || cache_pos[i + 1] > file_size) {
            throw std::runtime_error("invalid hcpe3 cache index order: " + file);
        }
    }

    const auto extension_pos = out.find_last_of('.');
    const auto separator_pos = out.find_last_of("/\\\\");
    const bool has_extension = extension_pos != std::string::npos
        && (separator_pos == std::string::npos || extension_pos > separator_pos);
    const std::string base = has_extension ? out.substr(0, extension_pos) : out;
    const std::string extension = has_extension ? out.substr(extension_pos) : "";

    for (size_t split = 0; split < num_split; ++split) {
        const size_t begin = num * split / num_split;
        const size_t end = num * (split + 1) / num_split;
        const size_t split_num = end - begin;

        std::ostringstream path;
        path << base << '-' << std::setfill('0') << std::setw(3) << split + 1 << extension;
        std::ofstream ofs(path.str(), std::ios::binary);
        if (!ofs) {
            throw std::runtime_error("failed to open output hcpe3 cache: " + path.str());
        }

        ofs.seekp(sizeof(split_num) + sizeof(size_t) * split_num, std::ios_base::beg);
        std::vector<size_t> out_pos;
        out_pos.reserve(split_num);
        std::vector<char> buffer;
        for (size_t i = begin; i < end; ++i) {
            const size_t size = cache_pos[i + 1] - cache_pos[i];
            buffer.resize(size);
            cache.seekg(cache_pos[i], std::ios_base::beg);
            if (!cache.read(buffer.data(), size)) {
                throw std::runtime_error("failed to read hcpe3 cache body: " + file);
            }
            out_pos.emplace_back(static_cast<size_t>(ofs.tellp()));
            ofs.write(buffer.data(), size);
            if (!ofs) {
                throw std::runtime_error("failed to write hcpe3 cache body: " + path.str());
            }
        }

        ofs.seekp(0, std::ios_base::beg);
        ofs.write((const char*)&split_num, sizeof(split_num));
        ofs.write((const char*)out_pos.data(), sizeof(size_t) * split_num);
        if (!ofs) {
            throw std::runtime_error("failed to write hcpe3 cache index: " + path.str());
        }
        std::cout << path.str() << " position num = " << split_num << std::endl;
    }
}

// キャッシュの方策と価値をモデルで再評価して加重平均を求める
// モデルの推論結果を受け取る
// 事前にキャッシュがロードされていること
// alpha: 加重平均の係数
// dropoff: モデルの推論結果の方策の確率をトップから何%低下までを採用するか
// temperature: softmax温度パラメータ
void __hcpe3_cache_re_eval(const size_t len, char* ndindex, char* ndlogits, char* ndvalue, const float alpha_p, const float alpha_v, const float alpha_r, const float dropoff, const int limit_candidates, const float temperature) {
    size_t* index = reinterpret_cast<size_t*>(ndindex);
    auto logits = reinterpret_cast<float(*)[9 * 9 * MAX_MOVE_LABEL_NUM]>(ndlogits);
    float* values = reinterpret_cast<float*>(ndvalue);

    if (alpha_p > 0 && (!(temperature > 0) || !std::isfinite(temperature))) {
        throw std::invalid_argument("hcpe3 re-evaluation temperature must be finite and positive");
    }

    const size_t start_index = trainingData.size();
    trainingData.resize(trainingData.size() + len);

    const auto softmax = [](std::vector<float>& probabilities, const float temperature) {
        float max = -std::numeric_limits<float>::infinity();
        for (int i = 0; i < probabilities.size(); i++) {
            const float x = probabilities[i];
            if (x > max) {
                max = x;
            }
        }
        // 温度で割る前に最大値を引き、最大要素の exp(0) = 1 を保証する
        float sum = 0.0f;
        for (int i = 0; i < probabilities.size(); i++) {
            float& x = probabilities[i];
            // 減算前にdoubleへ昇格し、floatの両極値の差も保持する
            x = static_cast<float>(std::exp((static_cast<double>(x) - max) / temperature));
            sum += x;
        }
        // normalize
        for (int i = 0; i < probabilities.size(); i++) {
            float& x = probabilities[i];
            x /= sum;
        }
    };

    const auto re_eval = [&](const size_t task, const size_t begin, const size_t end) {
        for (size_t i = begin; i < end; i++) {
            auto& hcpe3 = trainingData[i + start_index];
            hcpe3 = get_cache(cache_streams[task], index[i]);

            if (alpha_p > 0) {
                Position pos;
                pos.set(hcpe3.hcp);

                // 合法手でフィルタする
                MoveList<Legal> ml(pos);
                std::vector<float> probabilities;
                probabilities.reserve(ml.size());
                std::vector<u16> legal_moves;
                legal_moves.reserve(ml.size());
                for (; !ml.end(); ++ml) {
                    const u16 move16 = (u16)ml.move().proFromAndTo();
                    const int move_label = make_move_label(move16, pos.turn());
                    probabilities.emplace_back(logits[i][move_label]);
                    legal_moves.emplace_back(move16);
                }
                // softmax
                softmax(probabilities, temperature);

                // 確率でフィルタする
                float threshold = 1.0f / MaxLegalMoves;
                if (probabilities.size() > limit_candidates) {
                    std::vector<float> sorted_probabilities = probabilities;
                    std::nth_element(sorted_probabilities.begin(), sorted_probabilities.begin() + (limit_candidates - 1), sorted_probabilities.end(), std::greater<float>());
                    if (sorted_probabilities[limit_candidates - 1] > threshold)
                        threshold = sorted_probabilities[limit_candidates - 1];
                    const auto max_it = std::max_element(sorted_probabilities.begin(), sorted_probabilities.begin() + limit_candidates);
                    if (*max_it - dropoff > threshold)
                        threshold = *max_it - dropoff;
                }
                else {
                    const auto max_it = std::max_element(probabilities.begin(), probabilities.end());
                    if (*max_it - dropoff > threshold)
                        threshold = *max_it - dropoff;
                }
                float sum = 0;
                std::unordered_map<u16, float> filtered_probabilities;
                for (size_t j = 0; j < probabilities.size(); ++j) {
                    if (probabilities[j] >= threshold) {
                        filtered_probabilities[legal_moves[j]] = probabilities[j];
                        sum += probabilities[j];
                    }
                }
                // 正規化
                for (auto& probability : filtered_probabilities) {
                    probability.second /= sum;
                }
                assert(filtered_probabilities.size() > 0);

                // マージ
                if (alpha_p == 1) {
                    hcpe3.candidates = std::move(filtered_probabilities);
                }
                else {
                    for (auto& kv1 : hcpe3.candidates) {
                        auto itr2 = filtered_probabilities.find(kv1.first);
                        if (itr2 == filtered_probabilities.end()) {
                            kv1.second = kv1.second / hcpe3.count * (1 - alpha_p);
                        }
                        else {
                            kv1.second = kv1.second / hcpe3.count * (1 - alpha_p) + itr2->second * alpha_p;
                        }
                    }
                    for (const auto& kv2 : filtered_probabilities) {
                        auto itr1 = hcpe3.candidates.find(kv2.first);
                        if (itr1 == hcpe3.candidates.end()) {
                            hcpe3.candidates[kv2.first] = kv2.second * alpha_p;
                        }
                    }
                }
            }
            else {
                for (auto& kv1 : hcpe3.candidates) {
                    kv1.second /= hcpe3.count;
                }
            }
            if (alpha_v > 0) {
                hcpe3.value = hcpe3.value / hcpe3.count * (1 - alpha_v) + values[i] * alpha_v;
            }
            else {
                hcpe3.value /= hcpe3.count;
            }
            if (alpha_r > 0) {
                hcpe3.result = hcpe3.result / hcpe3.count * (1 - alpha_r) + values[i] * alpha_r;
            }
            else {
                hcpe3.result /= hcpe3.count;
            }
            hcpe3.count = 1;
        }
    };

    try {
        constexpr size_t threads = 4;
        open_cache_streams(std::min(len, threads));
        parallel_for(len, threads, re_eval);
    }
    catch (...) {
        // 処理途中のデータを残さない
        trainingData.resize(start_index);
        throw;
    }
}

void __hcpe3_reserve_train_data(unsigned int size) {
    trainingData.reserve(trainingData.size() + size);
}

template<typename T>
void printStat(std::vector<T>& values) {
    std::cout << "\tcount " << values.size() << "\n";
    if (values.empty()) return;

    auto sum = std::accumulate(values.begin(), values.end(), 0.0);
    const auto mean = (double)sum / values.size();

    double variance = std::accumulate(values.begin(), values.end(), 0.0, [mean](double sum, double value) { return sum + std::pow(value - mean, 2); }) / values.size();
    const auto std = std::sqrt(variance);

    std::sort(values.begin(), values.end());

    const auto percentile = [&values](const double q) {
        const double q_index = (values.size() - 1) * q;
        const size_t q_low = static_cast<size_t>(q_index);
        const size_t q_high = std::min(q_low + 1, values.size() - 1);
        return values[q_low] + (q_index - q_low) * (values[q_high] - values[q_low]);
    };

    std::cout << "\tmean  " << std::fixed << std::setprecision(4) << mean << "\n";
    std::cout << "\tstd   " << std << "\n";
    std::cout << "\tmin   " << values.front() << "\n";
    std::cout << "\t25%   " << percentile(0.25) << "\n";
    std::cout << "\t50%   " << percentile(0.5) << "\n";
    std::cout << "\t75%   " << percentile(0.75) << "\n";
    std::cout << "\tmax   " << values.back() << std::endl;
}

void __hcpe3_stat_cache() {
    const auto size = __hcpe3_get_cache_num();

    std::vector<int> counts;
    counts.reserve(size);
    std::vector<short> candidates;
    candidates.reserve(size);
    std::vector<float> values;
    values.reserve(size);
    std::vector<float> results;
    results.reserve(size);

    for (size_t i = 0; i < size; ++i) {
        const auto data = get_cache(i);
        counts.emplace_back(data.count);
        candidates.emplace_back((short)data.candidates.size());
        values.emplace_back(data.value / data.count);
        results.emplace_back(data.result / data.count);
    }

    std::cout << "counts:\n";
    printStat(counts);
    std::cout << "candidates:\n";
    printStat(candidates);
    std::cout << "values:\n";
    printStat(values);
    std::cout << "results:\n";
    printStat(results);
}

std::pair<int, int> __hcpe3_to_hcpe(const std::string& file1, const std::string& file2) {
    std::ifstream ifs(file1, std::ifstream::binary);
    std::ofstream ofs(file2, std::ifstream::binary);

    std::vector<MoveVisits> candidates;

    int positions = 0;
    int p = 0;
    for (; ifs; ++p) {
        HuffmanCodedPosAndEval3 hcpe3;
        ifs.read((char*)&hcpe3, sizeof(HuffmanCodedPosAndEval3));
        if (ifs.eof()) {
            break;
        }
        assert(hcpe3.moveNum <= 513);

        // 開始局面
        Position pos;
        if (!pos.set(hcpe3.hcp)) {
            std::stringstream ss;
            ss << "INCORRECT_HUFFMAN_CODE at " << file1 << "(" << p << ")";
            throw std::runtime_error(ss.str());
        }
        StateListPtr states{ new std::deque<StateInfo>(1) };

        for (int i = 0; i < hcpe3.moveNum; ++i) {
            MoveInfo moveInfo;
            ifs.read((char*)&moveInfo, sizeof(MoveInfo));
            assert(moveInfo.candidateNum <= 593);

            const Move move = move16toMove((Move)moveInfo.selectedMove16, pos);

            // candidateNum==0の手は読み飛ばす
            if (moveInfo.candidateNum > 0) {
                candidates.resize(moveInfo.candidateNum);
                ifs.read((char*)candidates.data(), sizeof(MoveVisits) * moveInfo.candidateNum);

                // 繰り返しと優越/劣等局面になる手は除く
                const auto draw = pos.moveIsDraw(move, 16);
                if (draw != RepetitionDraw && draw != RepetitionSuperior && draw != RepetitionInferior) {
                    HuffmanCodedPosAndEval hcpe = {};
                    hcpe.hcp = pos.toHuffmanCodedPos();
                    hcpe.eval = moveInfo.eval;
                    hcpe.bestMove16 = moveInfo.selectedMove16;
                    hcpe.gameResult = (GameResult)hcpe3.result;

                    ofs.write((char*)&hcpe, sizeof(hcpe));
                    positions++;
                }
            }

            pos.doMove(move, states->emplace_back(StateInfo()));
        }
    }
    return std::make_pair(p, positions);
}

namespace {

constexpr u16 HCPE3_MAX_MOVE_NUM = 513;
constexpr u16 HCPE3_MAX_CANDIDATE_NUM = MaxLegalMoves - 1;
constexpr int HCPE3_MATE_SCORE = 30000;

enum class Hcpe3ReadResult {
    Ok,
    Eof,
    Truncated,
};

struct Hcpe3ParsedMove {
    MoveInfo moveInfo;
    std::vector<MoveVisits> visits;
};

struct Hcpe3ParsedGame {
    HuffmanCodedPos start;
    u8 result;
    u8 gameInfo;
    std::vector<HuffmanCodedPos> positions;
    std::vector<bool> inChecks;
    std::vector<Hcpe3ParsedMove> moves;
};

struct Hcpe3MergeOptions {
    bool outMaxmove;
    bool outMate;
    bool outBrinkmate;
};

struct Hcpe3MergedMove {
    u16 selectedMove16;
    int64_t evalSum;
    uint64_t count;
    std::unordered_map<u16, uint64_t> visitSums;
};

struct Hcpe3MergedGame {
    HuffmanCodedPos start;
    u8 result;
    u8 gameInfo;
    bool active;
    std::vector<HuffmanCodedPos> positions;
    std::vector<Hcpe3MergedMove> moves;
};

struct Hcpe3SuffixKey {
    HuffmanCodedPos hcp;
    u8 result;
    u8 gameInfo;
    size_t length;
    uint64_t hash;

    bool operator==(const Hcpe3SuffixKey& other) const {
        return result == other.result && gameInfo == other.gameInfo && length == other.length && hash == other.hash && hcp == other.hcp;
    }
};

struct Hcpe3SuffixKeyHash {
    std::size_t operator()(const Hcpe3SuffixKey& key) const {
        size_t h = std::hash<HuffmanCodedPos>()(key.hcp);
        h ^= std::hash<uint64_t>()(key.hash) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        h ^= std::hash<size_t>()(key.length) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        h ^= std::hash<unsigned int>()(key.result) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        h ^= std::hash<unsigned int>()(key.gameInfo) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        return h;
    }
};

struct Hcpe3SuffixLocation {
    size_t gameIndex;
    size_t offset;
};

struct Hcpe3MergeStats {
    size_t fileNum = 0;
    size_t corruptedFileNum = 0;
    size_t rawGameNum = 0;
    size_t zeroMoveSkippedNum = 0;
    size_t maxMoveSkippedNum = 0;
    size_t filteredToZeroMoveNum = 0;
    size_t truncatedGameNum = 0;
};

Hcpe3ReadResult read_hcpe3_exact(std::ifstream& ifs, char* dst, const std::streamsize size) {
    if (size == 0) {
        return Hcpe3ReadResult::Ok;
    }

    ifs.read(dst, size);
    if (ifs) {
        return Hcpe3ReadResult::Ok;
    }
    if (ifs.gcount() == 0 && ifs.eof()) {
        return Hcpe3ReadResult::Eof;
    }
    return Hcpe3ReadResult::Truncated;
}

uint64_t hcpe3_hash_move(const uint64_t hash, const u16 move16) {
    uint64_t h = hash ^ move16;
    h *= 1099511628211ULL;
    h ^= h >> 32;
    return h;
}

std::vector<uint64_t> hcpe3_suffix_hashes(const Hcpe3ParsedGame& game) {
    std::vector<uint64_t> hashes(game.moves.size() + 1);
    hashes[game.moves.size()] = 1469598103934665603ULL ^ game.result;
    for (size_t i = game.moves.size(); i > 0; --i) {
        hashes[i - 1] = hcpe3_hash_move(hashes[i], game.moves[i - 1].moveInfo.selectedMove16);
    }
    return hashes;
}

std::vector<uint64_t> hcpe3_suffix_hashes(const Hcpe3MergedGame& game) {
    std::vector<uint64_t> hashes(game.moves.size() + 1);
    hashes[game.moves.size()] = 1469598103934665603ULL ^ game.result;
    for (size_t i = game.moves.size(); i > 0; --i) {
        hashes[i - 1] = hcpe3_hash_move(hashes[i], game.moves[i - 1].selectedMove16);
    }
    return hashes;
}

Hcpe3SuffixKey hcpe3_make_suffix_key(const Hcpe3ParsedGame& game, const std::vector<uint64_t>& hashes, const size_t offset) {
    return Hcpe3SuffixKey{ game.positions[offset], game.result, game.gameInfo, game.moves.size() - offset, hashes[offset] };
}

Hcpe3SuffixKey hcpe3_make_suffix_key(const Hcpe3MergedGame& game, const std::vector<uint64_t>& hashes, const size_t offset) {
    return Hcpe3SuffixKey{ game.positions[offset], game.result, game.gameInfo, game.moves.size() - offset, hashes[offset] };
}

bool hcpe3_suffix_equals(const Hcpe3ParsedGame& parsed, const size_t parsedOffset, const Hcpe3MergedGame& merged, const size_t mergedOffset) {
    const size_t length = parsed.moves.size() - parsedOffset;
    if (!merged.active || parsed.result != merged.result || parsed.gameInfo != merged.gameInfo || length != merged.moves.size() - mergedOffset) {
        return false;
    }
    if (!(parsed.positions[parsedOffset] == merged.positions[mergedOffset])) {
        return false;
    }
    for (size_t i = 0; i < length; ++i) {
        if (parsed.moves[parsedOffset + i].moveInfo.selectedMove16 != merged.moves[mergedOffset + i].selectedMove16) {
            return false;
        }
    }
    return true;
}

bool hcpe3_suffix_equals(const Hcpe3MergedGame& lhs, const size_t lhsOffset, const Hcpe3MergedGame& rhs, const size_t rhsOffset) {
    const size_t length = lhs.moves.size() - lhsOffset;
    if (!lhs.active || !rhs.active || lhs.result != rhs.result || lhs.gameInfo != rhs.gameInfo || length != rhs.moves.size() - rhsOffset) {
        return false;
    }
    if (!(lhs.positions[lhsOffset] == rhs.positions[rhsOffset])) {
        return false;
    }
    for (size_t i = 0; i < length; ++i) {
        if (lhs.moves[lhsOffset + i].selectedMove16 != rhs.moves[rhsOffset + i].selectedMove16) {
            return false;
        }
    }
    return true;
}

void hcpe3_merge_visits(Hcpe3MergedMove& dst, const std::vector<MoveVisits>& visits) {
    for (const auto& visit : visits) {
        dst.visitSums[visit.move16] += visit.visitNum;
    }
}

Hcpe3MergedGame hcpe3_make_merged_game(const Hcpe3ParsedGame& parsed) {
    Hcpe3MergedGame merged;
    merged.start = parsed.start;
    merged.result = parsed.result;
    merged.gameInfo = parsed.gameInfo;
    merged.active = true;
    merged.positions = parsed.positions;
    merged.moves.reserve(parsed.moves.size());

    for (const auto& move : parsed.moves) {
        Hcpe3MergedMove mergedMove;
        mergedMove.selectedMove16 = move.moveInfo.selectedMove16;
        mergedMove.evalSum = move.moveInfo.eval;
        mergedMove.count = 1;
        hcpe3_merge_visits(mergedMove, move.visits);
        merged.moves.emplace_back(std::move(mergedMove));
    }
    return merged;
}

void hcpe3_merge_parsed_into_merged(Hcpe3MergedGame& dst, const size_t dstOffset, const Hcpe3ParsedGame& src) {
    for (size_t i = 0; i < src.moves.size(); ++i) {
        auto& dstMove = dst.moves[dstOffset + i];
        const auto& srcMove = src.moves[i];
        dstMove.evalSum += srcMove.moveInfo.eval;
        dstMove.count++;
        hcpe3_merge_visits(dstMove, srcMove.visits);
    }
}

void hcpe3_merge_merged_into_merged(Hcpe3MergedGame& dst, const size_t dstOffset, const Hcpe3MergedGame& src) {
    for (size_t i = 0; i < src.moves.size(); ++i) {
        auto& dstMove = dst.moves[dstOffset + i];
        const auto& srcMove = src.moves[i];
        dstMove.evalSum += srcMove.evalSum;
        dstMove.count += srcMove.count;
        for (const auto& kv : srcMove.visitSums) {
            dstMove.visitSums[kv.first] += kv.second;
        }
    }
}

void hcpe3_add_suffixes(
    std::unordered_multimap<Hcpe3SuffixKey, Hcpe3SuffixLocation, Hcpe3SuffixKeyHash>& suffixIndex,
    const std::vector<Hcpe3MergedGame>& games,
    const size_t gameIndex) {
    const auto& game = games[gameIndex];
    const auto hashes = hcpe3_suffix_hashes(game);
    for (size_t offset = 0; offset < game.moves.size(); ++offset) {
        suffixIndex.emplace(hcpe3_make_suffix_key(game, hashes, offset), Hcpe3SuffixLocation{ gameIndex, offset });
    }
}

void hcpe3_remove_suffixes(
    std::unordered_multimap<Hcpe3SuffixKey, Hcpe3SuffixLocation, Hcpe3SuffixKeyHash>& suffixIndex,
    const std::vector<Hcpe3MergedGame>& games,
    const size_t gameIndex) {
    const auto& game = games[gameIndex];
    const auto hashes = hcpe3_suffix_hashes(game);
    for (size_t offset = 0; offset < game.moves.size(); ++offset) {
        const auto range = suffixIndex.equal_range(hcpe3_make_suffix_key(game, hashes, offset));
        for (auto it = range.first; it != range.second;) {
            if (it->second.gameIndex == gameIndex) {
                it = suffixIndex.erase(it);
            }
            else {
                ++it;
            }
        }
    }
}

bool hcpe3_find_existing_suffix(
    const Hcpe3ParsedGame& parsed,
    const std::vector<uint64_t>& parsedHashes,
    const std::vector<Hcpe3MergedGame>& games,
    const std::unordered_multimap<Hcpe3SuffixKey, Hcpe3SuffixLocation, Hcpe3SuffixKeyHash>& suffixIndex,
    Hcpe3SuffixLocation& location) {
    if (parsed.moves.empty()) {
        return false;
    }

    const auto key = hcpe3_make_suffix_key(parsed, parsedHashes, 0);
    const auto range = suffixIndex.equal_range(key);
    for (auto itr = range.first; itr != range.second; ++itr) {
        const auto& candidate = itr->second;
        if (candidate.gameIndex < games.size() && hcpe3_suffix_equals(parsed, 0, games[candidate.gameIndex], candidate.offset)) {
            location = candidate;
            return true;
        }
    }
    return false;
}

std::vector<std::pair<size_t, size_t>> hcpe3_find_shorter_existing_games(
    const Hcpe3ParsedGame& parsed,
    const std::vector<uint64_t>& parsedHashes,
    const std::vector<Hcpe3MergedGame>& games,
    const std::unordered_multimap<Hcpe3SuffixKey, Hcpe3SuffixLocation, Hcpe3SuffixKeyHash>& suffixIndex) {
    std::vector<std::pair<size_t, size_t>> matches;
    std::unordered_map<size_t, bool> matchedGames;

    for (size_t offset = 1; offset < parsed.moves.size(); ++offset) {
        const auto key = hcpe3_make_suffix_key(parsed, parsedHashes, offset);
        const auto range = suffixIndex.equal_range(key);
        for (auto itr = range.first; itr != range.second; ++itr) {
            const auto& candidate = itr->second;
            if (candidate.offset != 0 || candidate.gameIndex >= games.size() || matchedGames[candidate.gameIndex]) {
                continue;
            }
            if (hcpe3_suffix_equals(parsed, offset, games[candidate.gameIndex], 0)) {
                matches.emplace_back(candidate.gameIndex, offset);
                matchedGames[candidate.gameIndex] = true;
            }
        }
    }
    return matches;
}

void hcpe3_add_game(
    const Hcpe3ParsedGame& parsed,
    std::vector<Hcpe3MergedGame>& games,
    std::unordered_multimap<Hcpe3SuffixKey, Hcpe3SuffixLocation, Hcpe3SuffixKeyHash>& suffixIndex) {
    if (parsed.moves.empty()) {
        return;
    }

    const auto parsedHashes = hcpe3_suffix_hashes(parsed);
    Hcpe3SuffixLocation location;
    if (hcpe3_find_existing_suffix(parsed, parsedHashes, games, suffixIndex, location)) {
        hcpe3_merge_parsed_into_merged(games[location.gameIndex], location.offset, parsed);
        return;
    }

    auto newGame = hcpe3_make_merged_game(parsed);
    const auto shorterMatches = hcpe3_find_shorter_existing_games(parsed, parsedHashes, games, suffixIndex);
    for (const auto& match : shorterMatches) {
        const size_t gameIndex = match.first;
        const size_t offset = match.second;
        if (!games[gameIndex].active || !hcpe3_suffix_equals(parsed, offset, games[gameIndex], 0)) {
            continue;
        }
        hcpe3_merge_merged_into_merged(newGame, offset, games[gameIndex]);
        hcpe3_remove_suffixes(suffixIndex, games, gameIndex);
        // スロットを残したまま無効化・解放し、他のgameIndexを維持する。
        games[gameIndex] = Hcpe3MergedGame{};
    }

    const size_t newIndex = games.size();
    games.emplace_back(std::move(newGame));
    hcpe3_add_suffixes(suffixIndex, games, newIndex);
}

bool hcpe3_is_normal_win(const Hcpe3ParsedGame& game) {
    const auto result = static_cast<GameResult>(game.result & 0x3);
    return (result == BlackWin || result == WhiteWin) &&
        !(game.result & (GAMERESULT_SENNICHITE | GAMERESULT_NYUGYOKU | GAMERESULT_MAXMOVE));
}

size_t hcpe3_brinkmate_move_num(const Hcpe3ParsedGame& game) {
    size_t positionIndex = game.moves.size();
    while (positionIndex >= 2 && positionIndex < game.inChecks.size() && game.inChecks[positionIndex]) {
        positionIndex -= 2;
    }
    if (positionIndex >= game.moves.size()) {
        return game.moves.size();
    }
    return std::min(game.moves.size(), positionIndex + 2);
}

size_t hcpe3_non_mate_move_num(const Hcpe3ParsedGame& game) {
    for (size_t moveNum = game.moves.size(); moveNum > 0; --moveNum) {
        if (std::abs(static_cast<int>(game.moves[moveNum - 1].moveInfo.eval)) < HCPE3_MATE_SCORE) {
            return moveNum;
        }
    }
    return 0;
}

bool hcpe3_apply_merge_options(Hcpe3ParsedGame& game, const Hcpe3MergeOptions& options, Hcpe3MergeStats& stats) {
    if ((game.result & GAMERESULT_MAXMOVE) && !options.outMaxmove) {
        stats.maxMoveSkippedNum++;
        return false;
    }

    size_t moveNum = game.moves.size();
    if (hcpe3_is_normal_win(game)) {
        if (options.outBrinkmate) {
            moveNum = std::min(moveNum, hcpe3_brinkmate_move_num(game));
        }
        else if (!options.outMate) {
            moveNum = std::min(moveNum, hcpe3_non_mate_move_num(game));
        }
    }

    if (moveNum < game.moves.size()) {
        stats.truncatedGameNum++;
        game.moves.resize(moveNum);
        game.positions.resize(moveNum);
        if (game.inChecks.size() > moveNum + 1) {
            game.inChecks.resize(moveNum + 1);
        }
    }
    if (game.moves.empty()) {
        stats.filteredToZeroMoveNum++;
        return false;
    }
    return !game.moves.empty();
}

bool hcpe3_read_game(std::ifstream& ifs, const std::string& filepath, const size_t gameIndex, Hcpe3ParsedGame& game, bool& cleanEof) {
    cleanEof = false;

    HuffmanCodedPosAndEval3 hcpe3;
    const auto headerResult = read_hcpe3_exact(ifs, reinterpret_cast<char*>(&hcpe3), sizeof(HuffmanCodedPosAndEval3));
    if (headerResult == Hcpe3ReadResult::Eof) {
        cleanEof = true;
        return false;
    }
    if (headerResult == Hcpe3ReadResult::Truncated || hcpe3.moveNum > HCPE3_MAX_MOVE_NUM) {
        return false;
    }

    Position pos;
    if (!pos.set(hcpe3.hcp)) {
        std::stringstream ss;
        ss << "INCORRECT_HUFFMAN_CODE at " << filepath << "(" << gameIndex << ")";
        throw std::runtime_error(ss.str());
    }
    StateListPtr states{ new std::deque<StateInfo>(1) };

    game.start = hcpe3.hcp;
    game.result = hcpe3.result;
    game.gameInfo = hcpe3.gameInfo;
    game.positions.clear();
    game.inChecks.clear();
    game.moves.clear();
    game.positions.reserve(hcpe3.moveNum);
    game.inChecks.reserve(static_cast<size_t>(hcpe3.moveNum) + 1);
    game.moves.reserve(hcpe3.moveNum);

    for (int i = 0; i < hcpe3.moveNum; ++i) {
        Hcpe3ParsedMove parsedMove;
        const auto moveInfoResult = read_hcpe3_exact(ifs, reinterpret_cast<char*>(&parsedMove.moveInfo), sizeof(MoveInfo));
        if (moveInfoResult != Hcpe3ReadResult::Ok || parsedMove.moveInfo.candidateNum > HCPE3_MAX_CANDIDATE_NUM) {
            return false;
        }

        parsedMove.visits.resize(parsedMove.moveInfo.candidateNum);
        const auto visitsResult = read_hcpe3_exact(
            ifs,
            reinterpret_cast<char*>(parsedMove.visits.data()),
            static_cast<std::streamsize>(sizeof(MoveVisits) * parsedMove.visits.size()));
        if (visitsResult != Hcpe3ReadResult::Ok) {
            return false;
        }

        const Move move = move16toMove((Move)parsedMove.moveInfo.selectedMove16, pos);
        if (!pos.moveIsPseudoLegal<false>(move)) {
            return false;
        }

        game.inChecks.emplace_back(pos.inCheck());
        game.positions.emplace_back(pos.toHuffmanCodedPos());
        game.moves.emplace_back(std::move(parsedMove));
        pos.doMove(move, states->emplace_back(StateInfo()));
    }
    game.inChecks.emplace_back(pos.inCheck());

    return true;
}

s16 hcpe3_average_eval(const Hcpe3MergedMove& move) {
    const auto average = static_cast<int64_t>(std::llround(static_cast<double>(move.evalSum) / static_cast<double>(move.count)));
    return static_cast<s16>(std::clamp<int64_t>(average, std::numeric_limits<s16>::min(), std::numeric_limits<s16>::max()));
}

u16 hcpe3_average_visit(const uint64_t sum, const uint64_t count) {
    uint64_t average = (sum + count / 2) / count;
    if (average == 0 && sum > 0) {
        average = 1;
    }
    return static_cast<u16>(std::min<uint64_t>(average, std::numeric_limits<u16>::max()));
}

std::vector<MoveVisits> hcpe3_average_visits(const Hcpe3MergedMove& move) {
    std::vector<MoveVisits> visits;
    visits.reserve(move.visitSums.size());
    for (const auto& kv : move.visitSums) {
        visits.emplace_back(kv.first, hcpe3_average_visit(kv.second, move.count));
    }
    std::sort(visits.begin(), visits.end(), [](const MoveVisits& a, const MoveVisits& b) {
        if (a.visitNum != b.visitNum) {
            return a.visitNum > b.visitNum;
        }
        return a.move16 < b.move16;
    });
    if (visits.size() > HCPE3_MAX_CANDIDATE_NUM) {
        std::stringstream ss;
        ss << "too many candidates after merge: " << visits.size();
        throw std::runtime_error(ss.str());
    }
    return visits;
}

void hcpe3_print_merge_stats(const Hcpe3MergeStats& stats, const std::vector<Hcpe3MergedGame>& games, const size_t mergedGameNum) {
    size_t blackWinNum = 0;
    size_t whiteWinNum = 0;
    size_t drawNum = 0;
    size_t sennichiteNum = 0;
    size_t nyugyokuNum = 0;
    size_t maxMoveNum = 0;
    size_t minMoves = std::numeric_limits<size_t>::max();
    size_t maxMoves = 0;
    uint64_t totalMoves = 0;

    for (const auto& game : games) {
        if (!game.active) {
            continue;
        }
        const size_t moveCount = game.moves.size();
        minMoves = std::min(minMoves, moveCount);
        maxMoves = std::max(maxMoves, moveCount);
        totalMoves += moveCount;

        const auto result = static_cast<GameResult>(game.result & 0x3);
        if (result == BlackWin) {
            blackWinNum++;
        }
        else if (result == WhiteWin) {
            whiteWinNum++;
        }
        else if (result == Draw) {
            drawNum++;
        }

        if (game.result & GAMERESULT_SENNICHITE) {
            sennichiteNum++;
        }
        if (game.result & GAMERESULT_NYUGYOKU) {
            nyugyokuNum++;
        }
        if (game.result & GAMERESULT_MAXMOVE) {
            maxMoveNum++;
        }
    }

    if (mergedGameNum == 0) {
        minMoves = 0;
    }
    const double averageMoves = mergedGameNum == 0 ? 0.0 : static_cast<double>(totalMoves) / static_cast<double>(mergedGameNum);

    std::cout << "Statistics" << std::endl;
    std::cout << "Files: " << stats.fileNum << std::endl;
    std::cout << "Files with truncated tail: " << stats.corruptedFileNum << std::endl;
    std::cout << "Raw games before averaging: " << stats.rawGameNum << std::endl;
    std::cout << "Skipped zero-move games: " << stats.zeroMoveSkippedNum << std::endl;
    std::cout << "Skipped max-move games: " << stats.maxMoveSkippedNum << std::endl;
    std::cout << "Skipped games filtered to zero moves: " << stats.filteredToZeroMoveNum << std::endl;
    std::cout << "Games truncated by output options: " << stats.truncatedGameNum << std::endl;
    std::cout << "Games after averaging: " << mergedGameNum << std::endl;
    std::cout << "Minimum moves: " << minMoves << std::endl;
    std::cout << "Maximum moves: " << maxMoves << std::endl;
    std::cout << "Average moves: " << std::fixed << std::setprecision(2) << averageMoves << std::endl;
    std::cout << "Black wins: " << blackWinNum << std::endl;
    std::cout << "White wins: " << whiteWinNum << std::endl;
    std::cout << "Draws: " << drawNum << std::endl;
    std::cout << "Games ended by sennichite: " << sennichiteNum << std::endl;
    std::cout << "Games ended by nyugyoku declaration: " << nyugyokuNum << std::endl;
    std::cout << "Games ended by max moves: " << maxMoveNum << std::endl;
}

} // namespace

void __hcpe3_merge(const std::vector<std::string>& files, const std::string& out, const bool outMaxmove, const bool outMate, const bool outBrinkmate) {
    const Hcpe3MergeOptions options{ outMaxmove, outMate, outBrinkmate };
    Hcpe3MergeStats stats;
    stats.fileNum = files.size();

    std::vector<Hcpe3MergedGame> games;
    std::unordered_multimap<Hcpe3SuffixKey, Hcpe3SuffixLocation, Hcpe3SuffixKeyHash> suffixIndex;

    for (const auto& filepath : files) {
        std::cout << filepath << std::endl;

        std::ifstream ifs(filepath, std::ifstream::binary);
        if (!ifs) {
            std::stringstream ss;
            ss << "failed to open " << filepath;
            throw std::runtime_error(ss.str());
        }

        bool corrupted = false;
        for (size_t gameIndex = 0;; ++gameIndex) {
            Hcpe3ParsedGame parsed;
            bool cleanEof = false;
            if (!hcpe3_read_game(ifs, filepath, gameIndex, parsed, cleanEof)) {
                if (!cleanEof) {
                    corrupted = true;
                }
                break;
            }
            stats.rawGameNum++;
            if (parsed.moves.empty()) {
                stats.zeroMoveSkippedNum++;
                continue;
            }
            if (!hcpe3_apply_merge_options(parsed, options, stats)) {
                continue;
            }
            hcpe3_add_game(parsed, games, suffixIndex);
        }

        if (corrupted) {
            stats.corruptedFileNum++;
        }
    }

    size_t mergedGameNum = 0;
    {
        std::ofstream ofs(out, std::ios::binary);
        if (!ofs) {
            std::stringstream ss;
            ss << "failed to open " << out;
            throw std::runtime_error(ss.str());
        }

        for (const auto& game : games) {
            if (!game.active) {
                continue;
            }

            HuffmanCodedPosAndEval3 hcpe3{};
            hcpe3.hcp = game.start;
            hcpe3.moveNum = static_cast<u16>(game.moves.size());
            hcpe3.result = game.result;
            hcpe3.gameInfo = game.gameInfo;
            ofs.write(reinterpret_cast<const char*>(&hcpe3), sizeof(HuffmanCodedPosAndEval3));

            for (const auto& move : game.moves) {
                const auto visits = hcpe3_average_visits(move);
                MoveInfo moveInfo{};
                moveInfo.selectedMove16 = move.selectedMove16;
                moveInfo.eval = hcpe3_average_eval(move);
                moveInfo.candidateNum = static_cast<u16>(visits.size());
                ofs.write(reinterpret_cast<const char*>(&moveInfo), sizeof(MoveInfo));
                if (!visits.empty()) {
                    ofs.write(reinterpret_cast<const char*>(visits.data()), sizeof(MoveVisits) * visits.size());
                }
            }

            mergedGameNum++;
        }
    }

    hcpe3_print_merge_stats(stats, games, mergedGameNum);
}

std::pair<int, int> __hcpe3_clean(const std::string& file1, const std::string& file2) {
    std::ifstream ifs(file1, std::ifstream::binary);
    std::ofstream ofs(file2, std::ifstream::binary);

    int positions = 0;
    int p = 0;
    for (; ifs; ++p) {
        HuffmanCodedPosAndEval3 hcpe3;
        ifs.read((char*)&hcpe3, sizeof(HuffmanCodedPosAndEval3));
        if (ifs.eof()) {
            break;
        }
        assert(hcpe3.moveNum <= 513);

        // 開始局面
        Position pos;
        if (!pos.set(hcpe3.hcp)) {
            std::stringstream ss;
            ss << "INCORRECT_HUFFMAN_CODE at " << file1 << "(" << p << ")";
            throw std::runtime_error(ss.str());
        }
        StateListPtr states{ new std::deque<StateInfo>(1) };

        std::vector<std::pair<MoveInfo, std::vector<MoveVisits>>> moveInfos;
        moveInfos.reserve(hcpe3.moveNum);
        for (int i = 0; i < hcpe3.moveNum; ++i) {
            auto& moveInfo = moveInfos.emplace_back();
            ifs.read((char*)&moveInfo.first, sizeof(MoveInfo));
            if (ifs.eof()) {
                std::cout << "read error" << std::endl;
                return std::make_pair(p, positions);
            }
            assert(moveInfo.first.candidateNum <= 593);

            const Move move = move16toMove((Move)moveInfo.first.selectedMove16, pos);
            if (!pos.moveIsPseudoLegal<false>(move)) {
                std::stringstream ss;
                ss << "illegal move at " << file1 << "(" << p << ")";
                throw std::runtime_error(ss.str());
            }

            if (moveInfo.first.candidateNum > 0) {
                moveInfo.second.resize(moveInfo.first.candidateNum);
                ifs.read((char*)moveInfo.second.data(), sizeof(MoveVisits) * moveInfo.first.candidateNum);
                if (ifs.eof()) {
                    std::cout << "read error" << std::endl;
                    return std::make_pair(p, positions);
                }
                positions++;
            }

            pos.doMove(move, states->emplace_back(StateInfo()));
        }
        ofs.write((char*)&hcpe3, sizeof(HuffmanCodedPosAndEval3));
        for (const auto& moveInfo : moveInfos) {
            ofs.write((char*)&moveInfo.first, sizeof(MoveInfo));
            if (moveInfo.first.candidateNum > 0)
                ofs.write((char*)moveInfo.second.data(), sizeof(MoveVisits) * moveInfo.first.candidateNum);
        }
    }
    return std::make_pair(p, positions);
}

unsigned int __get_max_features2_nyugyoku_num() {
#ifdef NYUGYOKU_FEATURES
    return MAX_FEATURES2_NYUGYOKU_NUM;
#else
    return 0;
#endif
}
