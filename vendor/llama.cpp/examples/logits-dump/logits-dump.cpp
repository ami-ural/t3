// logits-dump.cpp - parity probe: dump last-token logits for a fixed id list.
// usage: logits-dump -m model.gguf --ids 1,26623,... [--capsule x.t3cap] [--out path.f32] [-ngl 99]
// writes raw f32[n_vocab] to --out and prints top-5 with token text.
#include "llama.h"
#include "common.h"
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

int main(int argc, char ** argv) {
    std::string model_path, capsule, out = "/tmp/t3_logits_ggml.f32", ids_s;
    int ngl = 99;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "-m" && i+1 < argc) model_path = argv[++i];
        else if (a == "--ids" && i+1 < argc) ids_s = argv[++i];
        else if (a == "--capsule" && i+1 < argc) capsule = argv[++i];
        else if (a == "--out" && i+1 < argc) out = argv[++i];
        else if (a == "-ngl" && i+1 < argc) ngl = std::atoi(argv[++i]);
    }
    if (model_path.empty() || ids_s.empty()) {
        fprintf(stderr, "usage: -m model --ids 1,2,3 [--capsule cap.t3cap] [--out path.f32] [-ngl 99]\n");
        return 1;
    }

    std::vector<llama_token> ids;
    {
        const char * s = ids_s.c_str();
        while (*s) {
            ids.push_back((llama_token) std::atoi(s));
            while (*s && *s != ',') ++s;
            if (*s) ++s;
        }
    }
    fprintf(stderr, "[probe] ids %zu, model %s\n", ids.size(), model_path.c_str());

    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = ngl;
    llama_model * model = llama_model_load_from_file(model_path.c_str(), mp);
    if (!model) { fprintf(stderr, "model load failed\n"); return 2; }

    if (!capsule.empty()) {
        const int rc = llama_t3_capsule_load(model, capsule.c_str());
        fprintf(stderr, "[probe] capsule %s -> rc %d\n", capsule.c_str(), rc);
        if (rc != 0) return 3;
    }

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 4096;
    cp.n_batch = 4096;
    cp.op_offload = false; // T3: один бэкенд, без split-графа (обрыв копии inpL на границе embd->слой0)
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) { fprintf(stderr, "ctx init failed\n"); return 4; }
    const int32_t n_layer = llama_model_n_layer(model);
    for (int32_t il = 0; il < n_layer; ++il) llama_set_embeddings_layer_inp(ctx, il, true); // T3: живые послойные пробы

    llama_batch_ext * batch = llama_batch_ext_init(ctx);
    for (size_t i = 0; i < ids.size(); ++i) {
        const int32_t idx = llama_batch_ext_add_token(batch, 0, ids[i]);
        const llama_pos pos = (llama_pos) i;
        llama_batch_ext_set_pos(batch, idx, &pos);
    }
    llama_batch_ext_set_output_logits(batch, (int) ids.size() - 1, true);
    if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) != 0) {
        fprintf(stderr, "process failed\n");
        return 5;
    }

    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);
    const float * logits = llama_get_logits(ctx);
    if (!logits) { fprintf(stderr, "no logits\n"); return 6; }

    FILE * f = fopen(out.c_str(), "wb");
    if (f) { fwrite(logits, sizeof(float), n_vocab, f); fclose(f); fprintf(stderr, "[probe] logits -> %s (%d)\n", out.c_str(), n_vocab); }
    else fprintf(stderr, "[probe] cannot write %s\n", out.c_str());

    std::vector<int> ord(n_vocab);
    for (int i = 0; i < n_vocab; ++i) ord[i] = i;
    std::partial_sort(ord.begin(), ord.begin() + std::min(5, n_vocab), ord.end(),
                      [&](int a, int b) { return logits[a] > logits[b]; });
    printf("top-5:\n");
    for (int i = 0; i < std::min(5, n_vocab); ++i) {
        char buf[64] = {0};
        llama_token_to_piece(vocab, ord[i], buf, sizeof(buf) - 1, 0, false);
        printf("  %d  %.4f  '%s'\n", ord[i], logits[ord[i]], buf);
    }
    return 0;
}
