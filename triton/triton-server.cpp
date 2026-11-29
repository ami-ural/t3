// triton-server.cpp — Тритон-рантайм: ОДИН бинарник = вычислитель (llama.cpp/ggml)
// + каркас (fetch, домены, эпистемика) + HTTP. Один домен на диалог, swap = мс.
//
//   POST /answer {"question": "..."}            -> {"answer", "provenance", "sec"}
//   POST /think  {"context": "..."}             -> действие агента (контракт каркаса)
//   POST /capsule {"file": "path.lora.gguf"}    -> swap домена (llama_set_adapters_lora)
//   GET  /health
//
// Конфиг домена/лупа — в метаданных GGUF (t3.loop.*, t3.capsule.*).
#include "llama.h"
#include "common.h"
#include "httplib.h"
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <mutex>
#include <string>
#include <vector>

#define TOK_FETCH      3
#define TOK_FETCH_END  4
#define TOK_EOS        1

struct Triton {
    llama_model   * model = nullptr;
    llama_context * ctx   = nullptr;
    const llama_vocab * vocab = nullptr;
    llama_batch_ext * batch = nullptr;
    llama_sampler * smpl = nullptr;
    llama_adapter_lora * capsule = nullptr;
    std::string active_domain;
    llama_pos n_cur = 0;              // сколько токенов уже в KV
    std::mutex mu;                    // один запрос за раз (v1)
};

static Triton T;

static bool model_load(const std::string & path, uint32_t n_ctx, int ngl) {
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = ngl;
    T.model = llama_model_load_from_file(path.c_str(), mp);
    if (!T.model) return false;

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx   = n_ctx;
    cp.n_batch = n_ctx;
    T.ctx = llama_init_from_model(T.model, cp);
    if (!T.ctx) return false;

    T.vocab = llama_model_get_vocab(T.model);
    T.batch = llama_batch_ext_init(T.ctx);

    auto sp = llama_sampler_chain_default_params();
    T.smpl = llama_sampler_chain_init(sp);
    llama_sampler_chain_add(T.smpl, llama_sampler_init_temp(0.0f)); // greedy по умолчанию
    llama_sampler_chain_add(T.smpl, llama_sampler_init_dist(LLAMA_DEFAULT_SEED));
    return true;
}

static bool capsule_swap(const std::string & lora_path) {
    std::lock_guard<std::mutex> lk(T.mu);
    if (T.capsule) { llama_adapter_lora_free(T.capsule); T.capsule = nullptr; }
    T.active_domain.clear();
    if (lora_path.empty()) { llama_set_adapters_lora(T.ctx, nullptr, 0, nullptr); return true; }
    T.capsule = llama_adapter_lora_init(T.model, lora_path.c_str());
    if (!T.capsule) return false;
    llama_adapter_lora * adps[1] = { T.capsule };
    float scales[1] = { 1.0f };
    llama_set_adapters_lora(T.ctx, adps, 1, scales);
    T.active_domain = lora_path;
    return true;
}

// прогнать батч токенов с позициями [pos0, pos0+n), выход логитов — последний токен
static bool eval_tokens(const llama_token * toks, int n, llama_pos pos0, bool logits_last) {
    llama_batch_ext_clear(T.batch);
    for (int i = 0; i < n; ++i) {
        const int32_t idx = llama_batch_ext_add_token(T.batch, 0, toks[i]);
        const llama_pos pos = pos0 + i;
        llama_batch_ext_set_pos(T.batch, idx, &pos);
    }
    if (logits_last) llama_batch_ext_set_output_logits(T.batch, n - 1, true);
    return llama_process(T.ctx, LLAMA_PROCESS_TYPE_DECODE, T.batch) == 0;
}

static int argmax_logits() {
    float * lg = llama_get_logits(T.ctx);
    const int nv = llama_vocab_n_tokens(T.vocab);
    int b = 0; float bv = -1e30f;
    for (int v = 0; v < nv; ++v) { if (lg[v] > bv) { bv = lg[v]; b = v; } }
    return b;
}

static std::string detok(llama_token t) {
    char buf[64];
    int n = llama_token_to_piece(T.vocab, t, buf, sizeof(buf), 0, false);
    return n > 0 ? std::string(buf, n) : std::string();
}

// генерация с fetch-контуром; возвращает текст, provenance — JSON-фрагменты через запятую
static std::string generate(const std::string & prompt, int max_tok, std::string & prov) {
    std::lock_guard<std::mutex> lk(T.mu);
    prov.clear();

    // ресет KV и позиции
    llama_memory_clear(llama_get_memory(T.ctx), true);
    T.n_cur = 0;

    const int n_prompt = -llama_tokenize(T.vocab, prompt.c_str(), (int) prompt.size(), nullptr, 0, true, true);
    std::vector<llama_token> ptoks(n_prompt);
    llama_tokenize(T.vocab, prompt.c_str(), (int) prompt.size(), ptoks.data(), n_prompt, true, true);
    if (!eval_tokens(ptoks.data(), n_prompt, 0, true)) return "[decode error]";
    T.n_cur = n_prompt;

    std::string out;
    for (int i = 0; i < max_tok; ++i) {
        llama_token t = (llama_token) argmax_logits();
        if (t == TOK_EOS) break;

        if (t == TOK_FETCH) {
            // ответить самим fetch-токеном в кэш, затем собрать запрос
            llama_token one = TOK_FETCH;
            if (!eval_tokens(&one, 1, T.n_cur, true)) break;
            T.n_cur += 1;
            std::vector<llama_token> q;
            for (int j = 0; j < 64; ++j) {
                llama_token qt = (llama_token) argmax_logits();
                if (qt == TOK_FETCH_END) break;
                q.push_back(qt);
                if (!eval_tokens(&qt, 1, T.n_cur, true)) break;
                T.n_cur += 1;
            }
            std::string query;
            for (auto x : q) query += detok(x);
            // хук каркаса: здесь BM25-поиск + подстановка <memory>. v1 — отметка в provenance.
            prov += "{\"fetch\": true, \"query\": \"" + query + "\"},";
            continue;
        }

        out += detok(t);
        llama_token one = t;
        if (!eval_tokens(&one, 1, T.n_cur, true)) break;
        T.n_cur += 1;
    }
    if (!prov.empty()) prov.pop_back();
    return out;
}

// минимальный JSON-value экстрактор ("key": "value")
static std::string jv(const std::string & body, const std::string & key) {
    auto p = body.find("\"" + key + "\"");
    if (p == std::string::npos) return "";
    p = body.find(':', p); if (p == std::string::npos) return "";
    p = body.find('"', p); if (p == std::string::npos) return "";
    auto e = body.find('"', p + 1);
    return body.substr(p + 1, e - p - 1);
}

int main(int argc, char ** argv) {
    std::string model_path = "t3.gguf";
    int port = 8471, ngl = 99;
    uint32_t n_ctx = 4096;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "-m" && i+1 < argc) model_path = argv[++i];
        else if (a == "--port" && i+1 < argc) port = std::atoi(argv[++i]);
        else if (a == "-ngl" && i+1 < argc) ngl = std::atoi(argv[++i]);
        else if (a == "-c" && i+1 < argc) n_ctx = (uint32_t) std::atoi(argv[++i]);
    }
    llama_backend_init();
    if (!model_load(model_path, n_ctx, ngl)) { fprintf(stderr, "[triton] нет модели %s\n", model_path.c_str()); return 1; }
    fprintf(stderr, "[triton] %s, ctx %u, GPU %d\n", model_path.c_str(), n_ctx, ngl);

    httplib::Server svr;
    svr.Post("/answer", [](const httplib::Request & req, httplib::Response & res) {
        std::string q = jv(req.body, "question");
        std::string prov;
        std::string ans = generate(q.empty() ? "..." : q, 200, prov);
        // экранируем кавычки минимально
        std::string esc; for (char c : ans) { if (c == '"') esc += "\\\""; else if (c == '\n') esc += "\\n"; else esc += c; }
        res.set_content("{\"answer\": \"" + esc + "\", \"provenance\": [" + prov + "], \"domain\": \"" + T.active_domain + "\"}", "application/json");
    });
    svr.Post("/think", [](const httplib::Request & req, httplib::Response & res) {
        std::string ctx = jv(req.body, "context");
        std::string prompt = ctx + "\n\nДействие (JSON): ";
        std::string prov;
        std::string ans = generate(prompt, 160, prov);
        std::string esc; for (char c : ans) { if (c == '"') esc += "\\\""; else if (c == '\n') esc += "\\n"; else esc += c; }
        res.set_content("{\"action\": \"" + esc + "\"}", "application/json");
    });
    svr.Post("/capsule", [](const httplib::Request & req, httplib::Response & res) {
        bool ok = capsule_swap(jv(req.body, "file"));
        res.set_content(std::string("{\"ok\": ") + (ok ? "true" : "false") + "}", "application/json");
    });
    svr.Get("/health", [](const httplib::Request &, httplib::Response & res) {
        res.set_content("{\"ok\": true, \"domain\": \"" + T.active_domain + "\"}", "application/json");
    });
    fprintf(stderr, "[triton] :%d\n", port);
    svr.listen("127.0.0.1", port);
    llama_backend_free();
    return 0;
}
