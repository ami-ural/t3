// triton-server.cpp — Тритон-рантайм: ОДИН бинарник = вычислитель (llama.cpp/ggml)
// + каркас (fetch+BM25+memory, домены-капсулы, сэмплер) + HTTP.
//
//   POST /answer {"question": "...", "temp": 0.0, "top_k": 0}  -> {"answer","provenance","sec"}
//   POST /think  {"context": "..."}             -> действие агента
//   POST /capsule {"file": "path.t3cap"|""}     -> swap/выгрузка домена (нативные тернарные капсулы)
//   GET  /health
//
// Стор: --store path/to/store.bin (T3ST01, экспорт export_store_cpp.py). До 3 сторов: --store a --store b ...
// Конфиг лупа/капсул — в метаданных GGUF (t3.loop.*, t3.capsule.*).
#include "llama.h"
#include "common.h"
#include "httplib.h"
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <map>
#include <mutex>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <chrono>
#include <random>
#include <vector>
#include <unordered_map>
#include <algorithm>

#define TOK_FETCH      3
#define TOK_FETCH_END  4
#define TOK_EOS        1
#define TOK_MEMORY     5
#define TOK_MEMORY_END 6
#define TOK_CHUNK_SEP  7

// ---- стор (T3ST01) ----
struct Store {
    int fd = -1;
    const uint8_t * base = nullptr;
    size_t size = 0;
    uint64_t n_terms = 0, n_docs = 0;
    double avg = 0;
    const uint8_t * terms_blob = nullptr;   // строки
    const uint8_t * term_table = nullptr;   // n_terms × 20 байт {u64 name_off, u32 df, u64 post_off}
    const uint8_t * postings = nullptr;     // df × 8 байт {u32 doc, u32 tf}
    const uint32_t * doclens = nullptr;
    const uint64_t * meta_offs = nullptr;
    std::string meta_path;
    bool ok = false;

    // mmap плоского индекса; meta_path — путь к chunks.meta.jsonl этого стора
    bool load(const std::string & bin_path, const std::string & mp) {
        fd = open(bin_path.c_str(), O_RDONLY);
        if (fd < 0) return false;
        struct stat st; fstat(fd, &st); size = st.st_size;
        base = (const uint8_t *) mmap(nullptr, size, PROT_READ, MAP_SHARED, fd, 0);
        if (base == MAP_FAILED) { close(fd); fd = -1; return false; }
        if (memcmp(base, "T3ST01", 6) != 0) { unload(); return false; }
        memcpy(&n_terms, base + 8, 8); memcpy(&n_docs, base + 16, 8); memcpy(&avg, base + 24, 8);
        const uint8_t * p = base + 32;
        terms_blob = p;
        // размер terms blob = сумма строк; таблица знает name_off — последний термин даёт верхнюю границу нетривиально.
        // Поэтому layout: terms_blob идёт ДО term_table, но границу между ними не знаем напрямую.
        // Хитрость: term_table размещён сразу после terms blob; найдём её по смещению:
        // terms blob заканчивается перед таблицей — но размер не записан. Исправляем чтением таблицы
        // через оффсет, вычисленный из header-расширения: вместо этого храним term_table_off в конце файла? Нет.
        // ПРОСТО: таблица идёт сразу после terms_blob; terms_blob оканчивается NUL'ом последней строки.
        // Ищем конец terms_blob: начиная с p, идём по NUL-terminated строкам ровно n_terms раз.
        const uint8_t * q = p;
        for (uint64_t i = 0; i < n_terms; ++i) { q += strlen((const char *) q) + 1; }
        term_table = q;
        postings = term_table + n_terms * 20;
        // postings blob size = последний post_off + df*8; но нам нужны doclens/meta_offs — они ПОСЛЕ постингов.
        // постинговый blob не имеет записанного размера -> вычислим: doclens_off = post_off_max.
        uint64_t max_end = 0;
        for (uint64_t i = 0; i < n_terms; ++i) {
            uint32_t df; uint64_t po;
            memcpy(&df, term_table + i*20 + 8, 4);
            memcpy(&po, term_table + i*20 + 12, 8);
            if (po + (uint64_t)df*8 > max_end) max_end = po + (uint64_t)df*8;
        }
        doclens = (const uint32_t *)(postings + max_end);
        meta_offs = (const uint64_t *)(doclens + n_docs);
        meta_path = mp;
        ok = true;
        return true;
    }
    void unload() {
        if (base) munmap((void *)base, size);
        if (fd >= 0) close(fd);
        *this = Store{};
    }
    // поиск термина: линейный mmap-скан таблицы — медленно; строим hash при загрузке
    // (term string -> index). Для v1 строим unordered_map один раз.
    std::unordered_map<std::string, uint32_t> term_idx;
    void build_index() {
        const uint8_t * p = terms_blob;
        for (uint64_t i = 0; i < n_terms; ++i) {
            term_idx[(const char *) p] = (uint32_t) i;
            p += strlen((const char *) p) + 1;
        }
    }
    // BM25 поиск: top-k документов. Возвращает индексы доков.
    std::vector<std::pair<float,uint32_t>> search(const std::vector<std::string> & qterms, int topk) {
        std::vector<float> scores(n_docs, 0.f);
        for (auto & qt : qterms) {
            auto it = term_idx.find(qt);
            if (it == term_idx.end()) continue;
            const uint8_t * te = term_table + (uint64_t)it->second * 20;
            uint64_t po; uint32_t dfv;
            memcpy(&dfv, te + 8, 4); memcpy(&po, te + 12, 8);   // layout: name_off u64 | df u32 | post_off u64
            const uint8_t * pp = postings + po;
            float idf = logf(1.0f + (float(n_docs) - dfv + 0.5f) / (dfv + 0.5f));
            for (uint32_t j = 0; j < dfv; ++j) {
                uint32_t doc, tf; memcpy(&doc, pp + j*8, 4); memcpy(&tf, pp + j*8 + 4, 4);
                float dl = float(doclens[doc]);
                scores[doc] += idf * (tf * 2.2f) / (tf + 1.2f * (1.f - 0.75f + 0.75f * dl / float(avg)));
            }
        }
        std::vector<std::pair<float,uint32_t>> top;
        for (uint32_t d = 0; d < n_docs; ++d)
            if (scores[d] > 0) top.emplace_back(scores[d], d);
        std::sort(top.begin(), top.end(), [](auto & a, auto & b){ return a.first > b.first; });
        if ((int)top.size() > topk) top.resize(topk);
        return top;
    }
    // чанк по doc index: читаем строку meta jsonl, достаём "raw"
    std::string chunk_raw(uint32_t doc) {
        FILE * f = fopen(meta_path.c_str(), "rb");
        if (!f) return "";
        fseeko(f, (off_t)meta_offs[doc], SEEK_SET);
        std::string line; char buf[65536]; size_t rd;
        while ((rd = fread(buf, 1, sizeof(buf), f)) > 0) {
            line.append(buf, rd);
            auto nl = line.find('\n');
            if (nl != std::string::npos) { line.resize(nl); break; }
        }
        fclose(f);
        // вырезать "raw": "..." (упрощённо: с конца, raw последнее поле)
        auto p = line.rfind("\"raw\": \"");
        if (p == std::string::npos) return "";
        p += 8;
        std::string out;
        for (size_t i = p; i < line.size(); ++i) {
            char c = line[i];
            if (c == '\\' && i + 1 < line.size()) { char n = line[++i]; if (n=='n') out+='\n'; else if (n=='t') out+='\t'; else out+=n; continue; }
            if (c == '"') break;
            out += c;
        }
        return out;
    }
};

// ---- реестр доменов (T3RG01, guided-поиск как domains.py) ----
struct DomainReg {
    struct Dom { std::string name, cap; std::unordered_map<std::string,int> tf; int len = 0; };
    std::vector<Dom> doms;
    double avg = 0;
    bool ok = false;
    bool load(const std::string & path) {
        FILE * f = fopen(path.c_str(), "rb");
        if (!f) return false;
        char mg[6]; uint32_t nd;
        if (fread(mg,1,6,f)!=6 || memcmp(mg,"T3RG01",6)) { fclose(f); return false; }
        if (fread(&nd,4,1,f)!=1) { fclose(f); return false; }
        for (uint32_t i=0;i<nd;++i) {
            Dom d;
            uint32_t nl, cl, nt, bl;
            if (fread(&nl,4,1,f)!=1) break; d.name.resize(nl); if (fread(&d.name[0],1,nl,f)!=nl) break;
            if (fread(&cl,4,1,f)!=1) break; d.cap.resize(cl);  if (fread(&d.cap[0],1,cl,f)!=cl) break;
            if (fread(&nt,4,1,f)!=1) break;
            if (fread(&bl,4,1,f)!=1) break;
            std::string blob(bl, '\0'); if (bl && fread(&blob[0],1,bl,f)!=bl) break;
            size_t p = 0;
            while (p < blob.size()) {
                size_t z = blob.find('\0', p);
                if (z == std::string::npos) z = blob.size();
                d.tf[blob.substr(p, z-p)]++;
                p = z + 1;
            }
            d.len = (int) d.tf.size();
            avg += d.len;
            doms.push_back(std::move(d));
        }
        fclose(f);
        if (!doms.empty()) avg /= doms.size();
        ok = !doms.empty();
        return true;
    }
    // BM25 по карточкам; возвращает индекс домена или -1; bs — скор победителя
    int search(const std::vector<std::string> & q, float * bs_out = nullptr) {
        if (!ok) return -1;
        int best = -1; float bs = 0;
        const int N = (int) doms.size();
        for (int i = 0; i < N; ++i) {
            float s = 0;
            for (auto & t : q) {
                auto it = doms[i].tf.find(t);
                if (it == doms[i].tf.end()) continue;
                int df = 0;
                for (auto & d2 : doms) if (d2.tf.count(t)) df++;
                float idf = logf(1.0f + (N - df + 0.5f)/(df + 0.5f));
                s += idf * (it->second * 2.2f) / (it->second + 1.2f*(1-0.75f+0.75f*doms[i].len/(float)avg));
            }
            if (s > bs) { bs = s; best = i; }
        }
        if (bs_out) *bs_out = bs;
        return best;
    }
};

struct Triton {
    llama_model   * model = nullptr;
    llama_context * ctx   = nullptr;
    const llama_vocab * vocab = nullptr;
    llama_batch_ext * batch = nullptr;
    std::vector<Store> stores;
    DomainReg reg;
    llama_pos n_cur = 0;
    std::mutex mu;
    std::string active_domain;   // путь активной капсулы (внутреннее сравнение)
    float guided_min = 1.5f;     // порог BM25 для guided (ниже — сброс домена, чистый ствол)
    std::string active_name;     // имя домена для ответов API
};
static Triton T;

static bool model_load(const std::string & path, uint32_t n_ctx, int ngl) {
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = ngl;
    T.model = llama_model_load_from_file(path.c_str(), mp);
    if (!T.model) return false;
    llama_t3_capsule_init(T.model);   // нулевые слоты капсул ДО резерва графа -> swap без пересборки
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = n_ctx; cp.n_batch = n_ctx;
    cp.op_offload = false; // T3: один бэкенд, без split-графа (обрыв копии inpL на границе embd->слой0)
    T.ctx = llama_init_from_model(T.model, cp);
    if (!T.ctx) return false;
    T.vocab = llama_model_get_vocab(T.model);
    T.batch = llama_batch_ext_init(T.ctx);
    return true;
}

static bool capsule_swap_locked(const std::string & path) {   // вызывать под T.mu
    if (path.empty()) { llama_t3_capsule_clear(T.model); T.active_domain.clear(); T.active_name.clear(); return true; }
    if (llama_t3_capsule_load(T.model, path.c_str()) != 0) return false;
    T.active_domain = path;
    return true;
}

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

static std::string detok(llama_token t) {
    char buf[64];
    int n = llama_token_to_piece(T.vocab, t, buf, sizeof(buf), 0, false);
    return n > 0 ? std::string(buf, n) : std::string();
}

// простейший токенизатор для запроса (BM25): без BPE-склейки — достаточно для поиска
static std::vector<std::string> query_terms(const std::string & q) {
    std::vector<std::string> out;
    std::string cur;
    for (char c : q) {
        unsigned char u = (unsigned char) c;
        if ((u >= '0' && u <= '9') || (u >= 'a' && u <= 'z') || (u >= 'A' && u <= 'Z') ||
            u >= 0x80 || u == '-') { cur += (char) tolower(u); }
        else { if (cur.size() >= 2) out.push_back(cur); cur.clear(); }
    }
    if (cur.size() >= 2) out.push_back(cur);
    return out;
}

// сэмплер: цепочка temp -> top_k -> dist. temp<=0 = greedy.
static llama_sampler * make_sampler(float temp, int top_k, uint32_t seed) {
    if (temp <= 0.f) return llama_sampler_init_greedy();
    llama_sampler * s = llama_sampler_chain_init(llama_sampler_chain_default_params());
    llama_sampler_chain_add(s, llama_sampler_init_temp(temp));
    if (top_k > 1) llama_sampler_chain_add(s, llama_sampler_init_top_k(top_k));
    llama_sampler_chain_add(s, llama_sampler_init_dist(seed));
    return s;
}

// генерация с fetch-контуром + BM25 + инъекция memory
static bool capsule_swap(const std::string & path) {
    std::lock_guard<std::mutex> lk(T.mu);
    return capsule_swap_locked(path);
}

// история токенов текущего диалога — для ре-префилла при смене домена
static std::vector<llama_token> g_hist;
// двухуровневая память сессии (решение заказчика 30.11): капсула живёт ТОЛЬКО на время ответа,
// отработанный Q+A накапливается в истории сессии; слои 15-28 между ходами стерильны.
static std::map<std::string, std::vector<llama_token>> g_sessions;
static const size_t HIST_MAX = 3500;   // бюджет истории; вытесненное уточнение уйдёт в fetch

static bool domain_swap_by_name(int dom_idx) {
    if (dom_idx < 0) return false;
    const std::string & cap = T.reg.doms[dom_idx].cap;
    if (cap == T.active_domain) return false;
    if (!capsule_swap_locked(cap)) return false;
    T.active_name = T.reg.doms[dom_idx].name;
    return true;
}

static std::string generate(const std::string & prompt, int max_tok, float temp, int top_k,
                            bool guided, std::string & prov, const std::string & session) {
    std::lock_guard<std::mutex> lk(T.mu);
    prov.clear();
    llama_memory_clear(llama_get_memory(T.ctx), true);
    T.n_cur = 0;

    // GUIDED пре-фетч: домен ищем ДО генерации, капсула активна с первого токена.
    // Жёсткий порог BM25 (калибровка 30.11: истинные домены 2.3-7.0, ложные ~1.1):
    // скор ниже порога -> капсула ВЫГРУЖАЕТСЯ, запрос идёт на чистый ствол.
    if (guided && T.reg.ok) {
        float bs = 0;
        int d = T.reg.search(query_terms(prompt), &bs);
        if (d >= 0 && bs >= T.guided_min) {
            if (domain_swap_by_name(d))
                prov += "{\"guided\": \"" + T.reg.doms[d].name + "\"},";
        } else if (!T.active_domain.empty()) {
            capsule_swap_locked("");   // нерелевантный запрос: сброс домена
            g_hist.clear();
            prov += "{\"cleared\": \"below_threshold\"},";
        }
    }

    // роутинг-прайм: капсула активна -> направляем state-блок модели в режим ответа из домена
    // (факт/диск), иначе незрелый роутер метит вопрос как "язык/веса" и игнорирует капсулу.
    std::string full = prompt;
    if (!T.active_domain.empty()) full += " [ст: тип=факт; опора=диск; риск=низ] Ответ:";

    const int n_prompt = -llama_tokenize(T.vocab, full.c_str(), (int) full.size(), nullptr, 0, true, true);
    std::vector<llama_token> ptoks(n_prompt);
    llama_tokenize(T.vocab, full.c_str(), (int) full.size(), ptoks.data(), n_prompt, true, true);
    // ход = история сессии + новый вопрос (префилл чистого ствола каждый ход)
    std::vector<llama_token> base = g_sessions[session];
    g_hist = base;
    g_hist.insert(g_hist.end(), ptoks.begin(), ptoks.end());
    if (!eval_tokens(g_hist.data(), (int) g_hist.size(), 0, true)) return "[decode error]";
    T.n_cur = (llama_pos) g_hist.size();

    uint32_t seed = (uint32_t) (std::chrono::high_resolution_clock::now().time_since_epoch().count());
    llama_sampler * smpl = make_sampler(temp, top_k, seed);
    std::string out;
    for (int i = 0; i < max_tok; ++i) {
        llama_token t = llama_sampler_sample(smpl, T.ctx, -1);
        if (t == TOK_EOS) break;

        if (t == TOK_FETCH) {
            llama_sampler_accept(smpl, t);
            llama_token one = TOK_FETCH;
            if (!eval_tokens(&one, 1, T.n_cur, true)) break;
            T.n_cur += 1;
            // собрать запрос до TOK_FETCH_END
            std::string query;
            for (int j = 0; j < 64; ++j) {
                llama_token qt = llama_sampler_sample(smpl, T.ctx, -1);
                if (qt == TOK_FETCH_END) break;
                query += detok(qt);
                llama_sampler_accept(smpl, qt);
                if (!eval_tokens(&qt, 1, T.n_cur, true)) break;
                T.n_cur += 1;
            }
            // каркас: поиск ДОМЕНА по запросу; смена -> swap + ре-префилл истории
            if (guided && T.reg.ok) {
                int d = T.reg.search(query_terms(query));
                if (d >= 0 && domain_swap_by_name(d)) {
                    prov += "{\"mid_swap\": \"" + T.reg.doms[d].name + "\"},";
                    llama_memory_clear(llama_get_memory(T.ctx), true);
                    T.n_cur = 0;
                    if (!eval_tokens(g_hist.data(), (int) g_hist.size(), 0, true)) break;
                    T.n_cur = (llama_pos) g_hist.size();
                }
            }
            // каркас: BM25 по сторам -> инъекция <memory>чанк</memory>
            bool injected = false;
            for (auto & st : T.stores) {
                if (!st.ok) continue;
                auto hits = st.search(query_terms(query), 1);
                if (hits.empty()) continue;
                std::string raw = st.chunk_raw(hits[0].second);
                if (raw.empty()) continue;
                // токенизировать чанк, обрезать до 320 токенов
                const int nc = -llama_tokenize(T.vocab, raw.c_str(), (int) raw.size(), nullptr, 0, false, false);
                if (nc <= 0) continue;
                std::vector<llama_token> ctoks(std::min(nc, 320));
                llama_tokenize(T.vocab, raw.c_str(), (int) raw.size(), ctoks.data(), (int) ctoks.size(), false, false);
                std::vector<llama_token> inj;
                inj.push_back(TOK_MEMORY);
                inj.insert(inj.end(), ctoks.begin(), ctoks.end());
                inj.push_back(TOK_MEMORY_END);
                if (!eval_tokens(inj.data(), (int) inj.size(), T.n_cur, true)) break;
                T.n_cur += inj.size();
                g_hist.insert(g_hist.end(), inj.begin(), inj.end());
                for (auto x : inj) llama_sampler_accept(smpl, x);
                prov += "{\"fetch\": true, \"query\": \"" + query + "\", \"store_hit\": " +
                        std::to_string(hits[0].first) + ", \"cid_doc\": " + std::to_string(hits[0].second) + "},";
                injected = true;
                break;
            }
            if (!injected) prov += "{\"fetch\": true, \"query\": \"" + query + "\", \"store_hit\": 0},";
            continue;
        }

        out += detok(t);
        llama_sampler_accept(smpl, t);
        llama_token one = t;
        if (!eval_tokens(&one, 1, T.n_cur, true)) break;
        T.n_cur += 1;
        g_hist.push_back(t);
    }
    llama_sampler_free(smpl);
    if (!prov.empty()) prov.pop_back();
    // двухуровневая память: капсула отработала ход -> выгрузка; ответ остаётся в истории сессии
    if (!T.active_domain.empty()) {
        capsule_swap_locked("");
        prov += prov.empty() ? "" : ",";
        prov += "{\"capsule_unloaded\": true}";
    }
    if (g_hist.size() > HIST_MAX) g_hist.erase(g_hist.begin(), g_hist.end() - HIST_MAX);
    g_sessions[session] = g_hist;
    return out;
}

static std::string jv(const std::string & body, const std::string & key) {
    auto p = body.find("\"" + key + "\"");
    if (p == std::string::npos) return "";
    p = body.find(':', p); if (p == std::string::npos) return "";
    // число или строка
    size_t v0 = body.find_first_not_of(" \t", p + 1);
    if (v0 == std::string::npos) return "";
    if (body[v0] == '"') { auto e = body.find('"', v0 + 1); return body.substr(v0 + 1, e - v0 - 1); }
    auto e = body.find_first_of(",}", v0);
    return body.substr(v0, e - v0);
}
static std::string jesc(const std::string & s) {
    std::string r; for (char c : s) { if (c=='"') r+="\\\""; else if (c=='\n') r+="\\n"; else if (c=='\t') r+=" "; else r+=c; } return r;
}

int main(int argc, char ** argv) {
    std::string model_path = "t3.gguf";
    int port = 8471, ngl = 99;
    uint32_t n_ctx = 4096;
    std::vector<std::pair<std::string,std::string>> stores;   // (store.bin, meta.jsonl dir)
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "-m" && i+1 < argc) model_path = argv[++i];
        else if (a == "--guided-min" && i+1 < argc) T.guided_min = std::atof(argv[++i]);
        else if (a == "--port" && i+1 < argc) port = std::atoi(argv[++i]);
        else if (a == "-ngl" && i+1 < argc) ngl = std::atoi(argv[++i]);
        else if (a == "-c" && i+1 < argc) n_ctx = (uint32_t) std::atoi(argv[++i]);
        else if (a == "--registry" && i+1 < argc) {
            if (T.reg.load(argv[++i])) fprintf(stderr, "[triton] реестр: %zu доменов\n", T.reg.doms.size());
            else fprintf(stderr, "[triton] реестр НЕ загружен\n");
        }
        else if (a == "--store" && i+1 < argc) {
            std::string d = argv[++i];
            stores.emplace_back(d + "/store.bin", d + "/chunks.meta.jsonl");
        }
    }
    llama_backend_init();
    if (!model_load(model_path, n_ctx, ngl)) { fprintf(stderr, "[triton] нет модели %s\n", model_path.c_str()); return 1; }
    fprintf(stderr, "[triton] %s, ctx %u, GPU %d\n", model_path.c_str(), n_ctx, ngl);

    for (auto & sp : stores) {
        Store st;
        if (st.load(sp.first, sp.second)) { st.build_index(); fprintf(stderr, "[triton] стор %s: %llu док\n", sp.first.c_str(), (unsigned long long)st.n_docs); T.stores.push_back(std::move(st)); }
        else fprintf(stderr, "[triton] стор НЕ загружен: %s\n", sp.first.c_str());
    }

    httplib::Server svr;
    svr.Post("/answer", [](const httplib::Request & req, httplib::Response & res) {
        std::string q = jv(req.body, "question");
        float temp = jv(req.body, "temp").empty() ? 0.f : std::stof(jv(req.body, "temp"));
        int top_k = jv(req.body, "top_k").empty() ? 0 : std::stoi(jv(req.body, "top_k"));
        std::string prov;
        std::string sess = jv(req.body, "session_id");
        std::string ans = generate(q.empty() ? "..." : q, 200, temp, top_k, true, prov, sess);
        res.set_content("{\"answer\": \"" + jesc(ans) + "\", \"provenance\": [" + prov + "], \"domain\": \"" + T.active_name + "\"}", "application/json");
    });
    svr.Post("/think", [](const httplib::Request & req, httplib::Response & res) {
        std::string ctx = jv(req.body, "context");
        std::string prov;
        std::string ans = generate(ctx + "\n\nДействие (JSON): ", 160, 0.f, 0, true, prov, "");
        res.set_content("{\"action\": \"" + jesc(ans) + "\"}", "application/json");
    });
    svr.Post("/capsule", [](const httplib::Request & req, httplib::Response & res) {
        bool ok = capsule_swap(jv(req.body, "file"));
        res.set_content(std::string("{\"ok\": ") + (ok ? "true" : "false") + "}", "application/json");
    });
    svr.Get("/search", [](const httplib::Request & req, httplib::Response & res) {
        std::string q = req.has_param("q") ? req.get_param_value("q") : "";
        std::string out = "[";
        for (auto & st : T.stores) {
            if (!st.ok) continue;
            auto hits = st.search(query_terms(q), 3);
            for (auto & h : hits) {
                std::string raw = st.chunk_raw(h.second);
                if (raw.size() > 200) raw.resize(200);
                out += std::string("{\"score\": ") + std::to_string(h.first) + ", \"doc\": " + std::to_string(h.second) + ", \"raw\": \"" + jesc(raw) + "\"},";
            }
        }
        if (out.back() == ',') out.pop_back();
        out += "]";
        res.set_content(out, "application/json");
    });
    svr.Get("/health", [](const httplib::Request &, httplib::Response & res) {
        std::string st; for (auto & s : T.stores) if (s.ok) st += std::to_string(s.n_docs) + ",";
        res.set_content("{\"ok\": true, \"domain\": \"" + T.active_name + "\", \"stores\": [" + st + "]}", "application/json");
    });
    fprintf(stderr, "[triton] :%d\n", port);
    svr.listen("127.0.0.1", port);
    llama_backend_free();
    return 0;
}
