// Adapted from the Phase 1 warm.cpp driver for repeated shapes in one process.
#define NOMINMAX
#include <windows.h>
#include "llama.h"
#include "ggml-cpu.h"
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

using Clock = std::chrono::steady_clock;
namespace fs = std::filesystem;

static void require(bool ok, const char *message) {
    if (!ok) throw std::runtime_error(message);
}

static void pin(DWORD_PTR mask, unsigned threads) {
    DWORD size = 0;
    GetLogicalProcessorInformation(nullptr, &size);
    std::vector<SYSTEM_LOGICAL_PROCESSOR_INFORMATION> topology(
        size / sizeof(SYSTEM_LOGICAL_PROCESSOR_INFORMATION));
    require(GetLogicalProcessorInformation(topology.data(), &size), "cannot query CPU topology");
    const bool frequency = (mask & 0xffff0000u) != 0;
    const DWORD_PTR ccd_mask = frequency ? 0xffff0000u : 0xffffu;
    unsigned cores = 0;
    bool cache_matches = false;
    for (const auto &item : topology) {
        if (item.Relationship == RelationProcessorCore && (item.ProcessorMask & mask)) {
            require(__builtin_popcountll(item.ProcessorMask & mask) == 1 &&
                    __builtin_popcountll(item.ProcessorMask) == 2 &&
                    (item.ProcessorMask & ccd_mask) == item.ProcessorMask, "unexpected SMT topology");
            ++cores;
        }
        if (item.Relationship == RelationCache && item.Cache.Level == 3 &&
            item.ProcessorMask == ccd_mask) {
            cache_matches = item.Cache.Size == (frequency ? 32 : 96) * 1024 * 1024;
        }
    }
    require(cache_matches && cores == threads && (mask & ~ccd_mask) == 0, "unexpected CCD topology");
    DWORD_PTR actual, system;
    require(SetProcessAffinityMask(GetCurrentProcess(), mask), "cannot set affinity");
    require(GetProcessAffinityMask(GetCurrentProcess(), &actual, &system) && actual == mask,
            "process affinity mismatch");
}

static void verify_modules(const fs::path &bin, const fs::path &omp) {
    for (auto name : {"llama.dll", "ggml-cpu.dll", "ggml-base.dll", "ggml.dll", "libomp140.x86_64.dll"}) {
        wchar_t path[32768];
        const auto mod = GetModuleHandleA(name);
        require(mod && GetModuleFileNameW(mod, path, 32768), "cannot resolve runtime module");
        const auto expected = std::string(name) == "libomp140.x86_64.dll" ? omp : bin / name;
        require(fs::equivalent(path, expected), "runtime module does not match manifest");
        fprintf(stderr, "module %ls\n", path);
    }
}

static uint64_t hash_bytes(uint64_t hash, const void *data, size_t size) {
    const auto *bytes = static_cast<const unsigned char *>(data);
    for (size_t i = 0; i < size; ++i) hash = (hash ^ bytes[i]) * UINT64_C(1099511628211);
    return hash;
}

static constexpr uint64_t fnv_offset = UINT64_C(14695981039346656037);
static const char *texts[] = {
    "The Ryzen 9 9950X3D uses stacked L3 cache to improve data locality.",
    "A river gauge records the height of the water every ten minutes during the spring flood.",
    "How do we evaluate a retrieval system when two documents contain nearly identical sentences?",
    "The orchestra rehearsed the final movement before the audience arrived at the concert hall.",
    "The hiking trail follows the eastern ridge until it reaches a small wooden bridge.",
    "The library catalog lists new books in several languages and formats.",
    "A small solar panel powers the weather station on the roof of the school.",
    "The museum examined the clay fragment before adding it to the permanent collection.",
};

struct Sample {
    uint64_t filetime;
    double ms;
    std::vector<uint64_t> outputs;
};

int main(int argc, char **argv) try {
    require(argc == 8 || argc == 9, "expected model mask threads batch bin omp stop-file [pilot-output]");
    // An orphaned worker holds this until its controller pipe closes.
    const auto mutex = CreateMutexW(nullptr, FALSE, L"Local\\x3d-research-inference-worker");
    require(mutex != nullptr, "cannot create worker mutex");
    const auto acquired = WaitForSingleObject(mutex, 15000);
    require(acquired == WAIT_OBJECT_0 || acquired == WAIT_ABANDONED, "another worker is active");
    const auto mask = strtoull(argv[2], nullptr, 16);
    const unsigned threads = atoi(argv[3]);
    const unsigned sequences = atoi(argv[4]);
    require(threads == 1 || threads == 2 || threads == 4 || threads == 8, "invalid thread count");
    require(sequences == 1 || sequences == 2 || sequences == 4 || sequences == 8, "invalid batch");
    pin(mask, threads);
    verify_modules(argv[5], argv[6]);
    const fs::path stop = argv[7];
    const bool probe_peers = argc == 9 && GetEnvironmentVariableW(L"X3D_SWEEP_PROBE_PEERS", nullptr, 0) > 0;
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    const auto model = std::unique_ptr<llama_model, decltype(&llama_model_free)>(
        llama_model_load_from_file(argv[1], mp), llama_model_free);
    require(model != nullptr, "model load failed");
    const auto *vocab = llama_model_get_vocab(model.get());
    const int training_limit = llama_model_n_ctx_train(model.get());
    const int width = llama_model_n_embd_out(model.get());
    require(width == 768, "unexpected embedding width");
    auto cp = llama_context_default_params();
    cp.n_ctx = cp.n_batch = cp.n_ubatch = 512 * sequences;
    cp.n_seq_max = sequences < 4 ? 4 : sequences;
    cp.kv_unified = true;
    cp.embeddings = true;
    cp.offload_kqv = cp.op_offload = false;
    cp.n_threads = cp.n_threads_batch = threads;
    const auto context = std::unique_ptr<llama_context, decltype(&llama_free)>(
        llama_init_from_model(model.get(), cp), llama_free);
    require(context != nullptr, "context initialization failed");
    auto *ctx = context.get();
    auto tp = ggml_threadpool_params_default(threads);
    tp.strict_cpu = true;
    for (unsigned cpu = 0; cpu < 32; ++cpu) tp.cpumask[cpu] = (mask >> cpu) & 1;
    auto *pool = ggml_threadpool_new(&tp);
    require(pool != nullptr, "threadpool creation failed");
    const auto detach = [ctx](ggml_threadpool *p) {
        llama_detach_threadpool(ctx);
        ggml_threadpool_free(p);
    };
    const std::unique_ptr<ggml_threadpool, decltype(detach)> owned_pool(pool, detach);
    llama_attach_threadpool(ctx, pool, nullptr);
    require(llama_pooling_type(ctx) == LLAMA_POOLING_TYPE_MEAN, "unexpected pooling mode");
    const auto batch = std::unique_ptr<llama_batch_ext, decltype(&llama_batch_ext_free)>(
        llama_batch_ext_init(ctx), llama_batch_ext_free);
    require(batch != nullptr, "batch initialization failed");
    printf("READY %d %u %u %u %u %llx %u\n", training_limit, llama_n_ctx(ctx), llama_n_ctx_seq(ctx),
           llama_n_batch(ctx), llama_n_ubatch(ctx), mask, llama_n_seq_max(ctx));
    fflush(stdout);

    unsigned length, warmups, repeats;
    while (scanf_s("%u %u %u", &length, &warmups, &repeats) == 3) {
        const unsigned total = length * sequences;
        if (length < 8 || length > 512 || length > unsigned(training_limit) ||
            length > llama_n_ctx_seq(ctx) || total > llama_n_ctx(ctx) ||
            total > llama_n_batch(ctx) || total > llama_n_ubatch(ctx) || sequences > llama_n_seq_max(ctx)) {
            puts("UNSUPPORTED context_or_batch_limit");
            fflush(stdout);
            continue;
        }
        llama_batch_ext_clear(batch.get());
        auto input = fnv_offset;
        std::vector<uint64_t> inputs;
        for (unsigned seq = 0; seq < sequences; ++seq) {
            const std::string text = probe_peers && seq > 0
                ? std::string("An unrelated input about gardens, migratory birds, and weather. ") + texts[seq]
                : texts[seq];
            std::string prompt = text;
            std::vector<llama_token> ids(2048);
            int count;
            while ((count = llama_tokenize(vocab, prompt.data(), int(prompt.size()), ids.data(),
                                           int(ids.size()), true, true)) < int(length)) {
                require(count > 0, "tokenization failed");
                prompt += " ";
                prompt += text;
            }
            const auto last = ids[count - 1];
            if (count > int(length) && (last == llama_vocab_sep(vocab) || last == llama_vocab_eos(vocab))) {
                ids[length - 1] = last;
            }
            require(!llama_vocab_get_add_bos(vocab) || ids.front() == llama_vocab_bos(vocab),
                    "missing BOS");
            require(!llama_vocab_get_add_eos(vocab) || ids[length - 1] == llama_vocab_eos(vocab),
                    "missing EOS");
            const auto bytes = length * sizeof(llama_token);
            const auto sequence_hash = hash_bytes(fnv_offset, ids.data(), bytes);
            for (auto previous : inputs) require(previous != sequence_hash, "duplicate sequence input");
            inputs.push_back(sequence_hash);
            input = hash_bytes(input, ids.data(), bytes);
            for (unsigned pos = 0; pos < length; ++pos) {
                const int index = llama_batch_ext_add_token(batch.get(), seq, ids[pos]);
                int position = pos;
                require(index == int(seq * length + pos) &&
                        llama_batch_ext_set_pos(batch.get(), index, &position) &&
                        llama_batch_ext_set_output_embd(batch.get(), index, true), "batch construction failed");
            }
        }
        std::vector<float> output(width * sequences);
        std::vector<Sample> samples;
        samples.reserve(repeats);
        const char *error = nullptr;
        for (unsigned rep = 0; rep < warmups + repeats; ++rep) {
            if (fs::exists(stop)) break;
            FILETIME utc{};
            if (rep >= warmups) GetSystemTimePreciseAsFileTime(&utc);
            const auto start = Clock::now();
            llama_memory_clear(llama_get_memory(ctx), true);
            if (llama_process(ctx, LLAMA_PROCESS_TYPE_ENCODE, batch.get()) != 0) {
                error = "encode_failed";
                break;
            }
            llama_synchronize(ctx);
            for (unsigned seq = 0; seq < sequences; ++seq) {
                const auto *embedding = llama_get_embeddings_seq(ctx, seq);
                if (!embedding) { error = "missing_sequence_embedding"; break; }
                double norm = 0;
                for (int j = 0; j < width; ++j) norm += double(embedding[j]) * embedding[j];
                if (!std::isfinite(norm) || norm <= 0) { error = "invalid_embedding_norm"; break; }
                const float inv = float(1 / sqrt(norm));
                for (int j = 0; j < width; ++j) output[seq * width + j] = embedding[j] * inv;
            }
            const auto end = Clock::now();
            if (error) break;
            if (rep < warmups) continue;
            const double latency = std::chrono::duration<double, std::milli>(end - start).count();
            Sample sample{(uint64_t(utc.dwHighDateTime) << 32) | utc.dwLowDateTime, latency, {}};
            for (unsigned seq = 0; seq < sequences; ++seq) {
                sample.outputs.push_back(hash_bytes(fnv_offset, output.data() + seq * width,
                                                    width * sizeof(float)));
            }
            samples.push_back(std::move(sample));
        }
        if (argc == 9 && !samples.empty() && !error) {
            const auto path = fs::path(argv[8]) / (std::to_string(length) + ".f32");
            FILE *file = nullptr;
            require(_wfopen_s(&file, path.c_str(), L"wb") == 0, "cannot save pilot embedding");
            const bool written = fwrite(output.data(), sizeof(float), output.size(), file) == output.size();
            require(fclose(file) == 0 && written, "pilot embedding write failed");
        }
        for (const auto &sample : samples) {
            printf("SAMPLE %llu %.9f %016llx", sample.filetime, sample.ms, input);
            for (auto hash : sample.outputs) printf(" %016llx", hash);
            puts("");
        }
        if (error) printf("FAILED %s\n", error);
        else if (samples.size() < repeats) puts("STOPPED");
        else puts("DONE");
        fflush(stdout);
        if (error || samples.size() < repeats) break;
    }
    return 0;
} catch (const std::exception &error) {
    fprintf(stderr, "worker error: %s\n", error.what());
    return 2;
}
