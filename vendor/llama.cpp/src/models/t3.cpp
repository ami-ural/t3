// models/t3.cpp — архитектура Т-3 (тернарная, луп ×N, слоты капсул) для llama.cpp.
// Конфиг читается из GGUF-ключей (дефолты = Т-3 v2):
//   t3.loop.z0/z1/passes  — слои [z0,z1) проходят `passes` раз (веса переиспользуются)
//   t3.capsule.z0/z1/rank — в слоях [z0,z1) резервируются слоты капсул (пока заглушки)
// Луп: n_layer_all = z0 + (z1-z0)*passes + (n_layer - z1) кэшей; весов n_layer.
#include "models.h"
#include <cstdio>
#include <cstring>

void llama_model_t3::load_arch_hparams(llama_model_loader & ml) {
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, hparams.f_norm_rms_eps);

    // --- луп из конфига ---
    uint32_t z0 = 8, z1 = 30, passes = 3;
    ml.get_key("t3.loop.z0",     z0,     false);
    ml.get_key("t3.loop.z1",     z1,     false);
    ml.get_key("t3.loop.passes", passes, false);
    loop_z0 = z0; loop_z1 = z1; loop_passes = passes;

    // --- капсулы из конфига (слоты резервируются; тензоры NOT_REQUIRED) ---
    ml.get_key("t3.capsule.z0",  capsule_z0,  false);
    ml.get_key("t3.capsule.z1",  capsule_z1,  false);
    ml.get_key("t3.capsule.rank", capsule_rank, false);

    const uint32_t n_phys = hparams.n_layer_all; // block_count из файла (физические веса)
    GGML_ASSERT(z1 <= n_phys && "t3.loop.z1 > block_count");

    // логические кэши: хвостовые + копии луп-зоны (веса переиспользуются)
    n_phys_layers = n_phys;
    hparams.n_layer_all = z0 + (z1 - z0) * passes + (n_phys - z1);

    // логический слой -> физический. Луп БЛОК-МАЖОРНЫЙ как в train_t3.py:
    // блок 8 применяется passes раз подряд, потом блок 9 и т.д. (не pass-major!)
    auto phys_of = [&](uint32_t il) -> uint32_t {
        if (il < z0) return il;
        if (il < z0 + (z1 - z0) * passes) return z0 + (il - z0) / passes;
        return z1 + (il - (z0 + (z1 - z0) * passes));
    };

    // per-layer массивы прочитаны по block_count=физ.слои; продлеваем на логические
    for (uint32_t il = n_phys; il < hparams.n_layer_all; ++il) {
        const uint32_t p = phys_of(il);
        hparams.n_head_arr[il]    = hparams.n_head_arr[p];
        hparams.n_head_kv_arr[il] = hparams.n_head_kv_arr[p];
        hparams.n_ff_arr[il]      = hparams.n_ff_arr[p];
    }

    // КАЖДЫЙ логический слой (включая проходы лупа) имеет СВОЙ независимый KV-слот —
    // точная семантика боевого лупа (== физ. развёртка 84 блока). kv_source = identity (default).

    switch (n_phys) {
        case 38: type = LLM_TYPE_3B; break;
        default: type = LLM_TYPE_UNKNOWN;
    }
}

void llama_model_t3::load_arch_tensors(llama_model_loader &) {
    LLAMA_LOAD_LOCALS;
    (void) n_layer; // супрессор: физических слоёв меньше n_layer_all

    tok_embd = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), {n_embd, n_vocab}, 0);

    output_norm = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM, "weight"), {n_embd}, 0);
    output      = create_tensor(tn(LLM_TENSOR_OUTPUT,      "weight"), {n_embd, n_vocab}, TENSOR_NOT_REQUIRED);
    if (output == NULL) {
        output = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), {n_embd, n_vocab}, TENSOR_DUPLICATED);
    }

    // весов ровно n_phys (физические) — луп переиспользует по конфигу
    for (uint32_t i = 0; i < n_phys_layers; ++i) {
        auto & layer = layers[i];

        layer.attn_norm = create_tensor(tn(LLM_TENSOR_ATTN_NORM, "weight", i), {n_embd}, 0);
        create_tensor_qkv(layer, i, n_embd, n_embd_head_k * n_head, n_embd_k_gqa, n_embd_v_gqa, 0);
        layer.wo = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "weight", i), {n_embd_head_k * n_head, n_embd}, 0);

        layer.ffn_norm = create_tensor(tn(LLM_TENSOR_FFN_NORM, "weight", i), {n_embd}, 0);
        layer.ffn_gate = create_tensor(tn(LLM_TENSOR_FFN_GATE, "weight", i), {n_embd, n_ff}, 0);
        layer.ffn_down = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "weight", i), {n_ff, n_embd}, 0);
        layer.ffn_up   = create_tensor(tn(LLM_TENSOR_FFN_UP,   "weight", i), {n_embd, n_ff}, 0);
    }
}


// ---- T3CAP02: нативная тернарная капсула ----
// Файл: "T3CAP02" + u32 rank + u32 nlayers + per (e, mat): A pk2 [r,K/4], Aα [r] f16, B pk2 [r,N/4], Bα [N] f16.
static inline float t3_h2f(uint16_t h) {
    uint32_t s = (uint32_t)(h & 0x8000u) << 16, e = (h >> 10) & 0x1F, f2 = h & 0x3FF;
    uint32_t u;
    if (e == 0) { if (!f2) u = s; else { float r = f2 * 5.9604644775390625e-8f; return (h & 0x8000) ? -r : r; } }
    else if (e == 31) u = s | 0x7F800000u | (f2 << 13);
    else u = s | ((e + 112u) << 23) | (f2 << 13);
    float r; memcpy(&r, &u, 4); return r;
}

void llama_model_t3::capsule_init() {
    if (cap.allocated) return;
    const int64_t D = hparams.n_embd, FF = (int64_t) hparams.n_ff(0);
    const int64_t r = capsule_rank;
    ggml_init_params iparams = { /*.mem_size*/ (size_t)64*1024*1024, /*.mem_buffer*/ nullptr, /*.no_alloc*/ true };
    cap.ctx.reset(ggml_init(iparams));
    ggml_context * ctx = cap.ctx.get();
    for (uint32_t z = capsule_z0; z < capsule_z1; ++z) {
        for (int mat = 0; mat < 3; ++mat) {
            const int64_t K = (mat == 2) ? FF : D;
            const int64_t N = (mat == 2) ? D : FF;
            cap.a[z][mat] = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, r);
            cap.b[z][mat] = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, r, N);
        }
    }
    ggml_backend_dev_t dev = devices.empty() ? nullptr : devices[0].dev;
    if (!dev) return;
    cap.buf.reset(ggml_backend_alloc_ctx_tensors_from_buft(ctx, ggml_backend_dev_buffer_type(dev)));
    if (!cap.buf) return;
    // занулить все слоты: A=0 -> B(A(x))=0 -> капсула в графе, но без эффекта
    for (uint32_t z = capsule_z0; z < capsule_z1; ++z) {
        for (int mat = 0; mat < 3; ++mat) {
            std::vector<float> za((size_t) ggml_nelements(cap.a[z][mat]), 0.0f);
            std::vector<float> zb((size_t) ggml_nelements(cap.b[z][mat]), 0.0f);
            ggml_backend_tensor_set(cap.a[z][mat], za.data(), 0, ggml_nbytes(cap.a[z][mat]));
            ggml_backend_tensor_set(cap.b[z][mat], zb.data(), 0, ggml_nbytes(cap.b[z][mat]));
        }
    }
    cap.allocated = true;
}

int32_t llama_model_t3::capsule_load(const std::string & path) {
    capsule_init();                       // слоты должны быть в графе с момента резерва
    if (!cap.allocated) return -6;
    FILE * f = fopen(path.c_str(), "rb");
    if (!f) return -1;
    auto rd = [&](void * dst, size_t n) { return fread(dst, 1, n, f) == n; };
    char magic[8]; uint32_t rank, nl;
    if (!rd(magic, 8) || memcmp(magic, "T3CAP02", 7) != 0 || !rd(&rank, 4) || !rd(&nl, 4)) { fclose(f); return -2; }
    if (rank != capsule_rank || nl != capsule_z1 - capsule_z0) { fclose(f); return -3; }

    const int64_t D = hparams.n_embd, FF = (int64_t) hparams.n_ff(0);
    const int64_t r = rank;

    for (uint32_t e = 0; e < nl; ++e) {
        const uint32_t z = capsule_z0 + e;
        for (int mat = 0; mat < 3; ++mat) {
            const int64_t K = (mat == 2) ? FF : D;
            const int64_t N = (mat == 2) ? D : FF;
            std::vector<uint8_t> pk_a((size_t)r * K / 4), pk_b((size_t)r * N / 4);
            std::vector<uint16_t> al_a(r), al_b(N);
            if (!rd(pk_a.data(), pk_a.size()) || !rd(al_a.data(), r*2) ||
                !rd(pk_b.data(), pk_b.size()) || !rd(al_b.data(), N*2)) { fclose(f); capsule_clear(); return -4; }

            // A {K, r}: a[k,j] = alpha_A[j] * code[j,k];  B {r, N}: b[j,n] = alpha_B[n] * code[j,n]
            // ggml-раскладка: у {K, r} ось K быстрейшая -> k + j*K; у {r, N} -> j + n*r
            std::vector<float> fa((size_t)K * r), fb((size_t)r * N);
            for (int64_t j = 0; j < r; ++j) {
                const float aa = t3_h2f(al_a[j]);
                for (int64_t k = 0; k < K; ++k)
                    fa[(size_t)k + (size_t)j * K] = aa * ((float)((pk_a[(size_t)j * (K/4) + k/4] >> (2*(k&3))) & 3) - 1.0f);
                for (int64_t n = 0; n < N; ++n)
                    fb[(size_t)j + (size_t)n * r] = t3_h2f(al_b[n]) * ((float)((pk_b[(size_t)j * (N/4) + n/4] >> (2*(n&3))) & 3) - 1.0f);
            }
            ggml_backend_tensor_set(cap.a[z][mat], fa.data(), 0, ggml_nbytes(cap.a[z][mat]));
            ggml_backend_tensor_set(cap.b[z][mat], fb.data(), 0, ggml_nbytes(cap.b[z][mat]));
        }
    }
    fclose(f);
    cap.active = true;
    cap.domain = path;
    return 0;
}

void llama_model_t3::capsule_clear() {
    if (cap.allocated) {                  // зануляем слоты, буфер/граф не трогаем
        for (uint32_t z = capsule_z0; z < capsule_z1; ++z) {
            for (int mat = 0; mat < 3; ++mat) {
                std::vector<float> za((size_t) ggml_nelements(cap.a[z][mat]), 0.0f);
                std::vector<float> zb((size_t) ggml_nelements(cap.b[z][mat]), 0.0f);
                ggml_backend_tensor_set(cap.a[z][mat], za.data(), 0, ggml_nbytes(cap.a[z][mat]));
                ggml_backend_tensor_set(cap.b[z][mat], zb.data(), 0, ggml_nbytes(cap.b[z][mat]));
            }
        }
    }
    cap.active = false;
    cap.domain.clear();
}

std::unique_ptr<llm_graph_context> llama_model_t3::build_arch_graph(const llm_graph_params & params) const {
    return std::make_unique<graph<false>>(params);
}

template <bool embed>
llama_model_t3::graph<embed>::graph(const llm_graph_params & params) : llm_graph_context(params) {
    const int64_t n_embd_head = hparams.n_embd_head_v();
    const llama_model_t3 & m  = static_cast<const llama_model_t3 &>(model);

    GGML_ASSERT(n_embd_head == hparams.n_embd_head_k());
    GGML_ASSERT(n_embd_head == n_rot);

    ggml_tensor * cur;
    ggml_tensor * inpL;

    inpL = build_inp_embd(model.tok_embd);
    ggml_tensor * inp_pos = build_inp_pos();

    using inp_attn_type = std::conditional_t<embed, llm_graph_input_attn_no_cache, llm_graph_input_attn_kv>;
    inp_attn_type * inp_attn = nullptr;
    if constexpr (embed) {
        inp_attn = build_attn_inp_no_cache();
    } else {
        inp_attn = build_attn_inp_kv();
    }

    const float kq_scale = hparams.f_attention_scale == 0.0f ? 1.0f/sqrtf(float(n_embd_head)) : hparams.f_attention_scale;

    ggml_tensor * inp_out_ids = build_inp_out_ids();

    const uint32_t z0 = m.loop_z0, z1 = m.loop_z1, passes = m.loop_passes;

    for (uint32_t il = 0; il < hparams.n_layer_all; ++il) {
        // физический слой: луп-зона БЛОК-МАЖОРНО (как train_t3.py): блок 8 х passes подряд, затем 9...
        uint32_t phys;
        if (il < z0) {
            phys = il;
        } else if (il < z0 + (z1 - z0) * passes) {
            phys = z0 + (il - z0) / passes;
        } else {
            phys = z1 + (il - (z0 + (z1 - z0) * passes));
        }
        GGML_ASSERT(phys < m.n_phys_layers);

        auto & L = model.layers[phys];
        res->t_layer_inp[il] = inpL;

        ggml_tensor * inpSA = inpL;

        // attention
        cur = build_norm(inpL, L.attn_norm, NULL, LLM_NORM_RMS, il);
        cb(cur, "attn_norm", il);

        {
            auto [Qcur, Kcur, Vcur] = build_qkv(L, cur, n_embd_head, n_head, n_head_kv, il);
            Qcur = build_rope(Qcur, inp_pos, il);
            Kcur = build_rope(Kcur, inp_pos, il);
            cur = build_attn(inp_attn, L.wo, NULL, Qcur, Kcur, Vcur, nullptr, nullptr, nullptr, kq_scale, il);
            cb(cur, "attn_out", il);
        }

        // как в llama: на последнем логическом слое граф считает только выходные токены
        // (иначе t_logits = {vocab, n_tokens} и generic код читает колонку 0 вместо последней)
        if (il == hparams.n_layer_all - 1 && inp_out_ids) {
            cur   = ggml_get_rows(ctx0,   cur, inp_out_ids);
            inpSA = ggml_get_rows(ctx0, inpSA, inp_out_ids);
        }

        ggml_tensor * ffn_inp = ggml_add(ctx0, cur, inpSA);
        cb(ffn_inp, "ffn_inp", il);

        // feed-forward (SwiGLU инлайн — нужны промежутки для капсулы)
        cur = build_norm(ffn_inp, L.ffn_norm, NULL, LLM_NORM_RMS, il);
        cb(cur, "ffn_norm", il);
        {
            ggml_tensor * h2 = cur;
            ggml_tensor * g  = build_lora_mm(L.ffn_gate, h2);
            ggml_tensor * u  = build_lora_mm(L.ffn_up,   h2);
            // нативная капсула: g += Bg(Ag·h2), u += Bu(Au·h2) — физ. слой, все проходы лупа
            if (m.cap.allocated && phys >= m.capsule_z0 && phys < m.capsule_z1) {
                for (int mat = 0; mat < 2; ++mat) {
                    ggml_tensor * z = ggml_mul_mat(ctx0, m.cap.a[phys][mat], h2);
                    ggml_tensor * d = ggml_mul_mat(ctx0, m.cap.b[phys][mat], z);
                    if (mat == 0) g = ggml_add(ctx0, g, d); else u = ggml_add(ctx0, u, d);
                }
            }
            ggml_tensor * act = ggml_mul(ctx0, ggml_silu(ctx0, g), u);
            cb(act, "ffn_act", il);
            cur = build_lora_mm(L.ffn_down, act);
            if (m.cap.allocated && phys >= m.capsule_z0 && phys < m.capsule_z1) {
                ggml_tensor * z = ggml_mul_mat(ctx0, m.cap.a[phys][2], act);
                cur = ggml_add(ctx0, cur, ggml_mul_mat(ctx0, m.cap.b[phys][2], z));
            }
        }
        cb(cur, "ffn_out", il);

        cur = ggml_add(ctx0, cur, ffn_inp);
        cb(cur, "ffn_out_res", il);

        cur = build_cvec(cur, il);
        cb(cur, "l_out", il);

        inpL = cur;
    }
    cur = inpL;

    cur = build_norm(cur, model.output_norm, NULL, LLM_NORM_RMS, -1);
    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    if constexpr (!embed) {
        cur = build_lora_mm(model.output, cur);
        cb(cur, "result_output", -1);
        res->t_logits = cur;
    }
    fprintf(stderr, "[t3dbg] embed=%d n_layer_all=%u t_logits=%p inp_out_ids=%p n_outputs=%u\n",
            (int) embed, (unsigned) hparams.n_layer_all, (void*) res->t_logits,
            (void*) inp_out_ids, (unsigned) params.n_outputs);
}

template struct llama_model_t3::graph<false>;
template struct llama_model_t3::graph<true>;
