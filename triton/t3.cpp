// models/t3.cpp — архитектура Т-3 (тернарная, луп ×N, слоты капсул) для llama.cpp.
// Конфиг читается из GGUF-ключей (дефолты = Т-3 v2):
//   t3.loop.z0/z1/passes  — слои [z0,z1) проходят `passes` раз (веса переиспользуются)
//   t3.capsule.z0/z1/rank — в слоях [z0,z1) резервируются слоты капсул (пока заглушки)
// Луп: n_layer_all = z0 + (z1-z0)*passes + (n_layer - z1) кэшей; весов n_layer.
#include "models.h"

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

    // логический слой -> физический (нужен для per-layer массивов и кэша)
    auto phys_of = [&](uint32_t il) -> uint32_t {
        if (il < z0) return il;
        if (il < z0 + (z1 - z0) * passes) return z0 + (il - z0) % (z1 - z0);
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

    const uint32_t z0 = m.loop_z0, z1 = m.loop_z1, passes = m.loop_passes;

    for (uint32_t il = 0; il < hparams.n_layer_all; ++il) {
        // физический слой: луп-зона маппится на (z0..z1), хвосты 1:1
        uint32_t phys;
        if (il < z0) {
            phys = il;
        } else if (il < z0 + (z1 - z0) * passes) {
            phys = z0 + (il - z0) % (z1 - z0);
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

        ggml_tensor * ffn_inp = ggml_add(ctx0, cur, inpSA);
        cb(ffn_inp, "ffn_inp", il);

        // feed-forward
        cur = build_norm(ffn_inp, L.ffn_norm, NULL, LLM_NORM_RMS, il);
        cb(cur, "ffn_norm", il);

        cur = build_ffn(cur,
                L.ffn_up,   NULL,
                L.ffn_gate, NULL,
                L.ffn_down, NULL,
                NULL,
                LLM_FFN_SILU, LLM_FFN_PAR, il);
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
}

template struct llama_model_t3::graph<false>;
template struct llama_model_t3::graph<true>;
