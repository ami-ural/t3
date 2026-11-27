#!/usr/bin/env python3
# serve.py — инференс-контур Т-3 с доменами дельт (п.2/п.4):
#   генерация -> детект <|fetch|> -> поиск домена (domains.py) -> загрузка дельты ->
#   генерация с подмешанной дельтой -> ответ с provenance -> выгрузка.
# Правило: один активный домен; новый fetch = swap (не сумма).
# Демо: python serve.py --demo   (створ ~step 333: fetch-рефлекс сырой, guided-режим честно помечен)
import argparse, json, os, sys, time
import mlx.core as mx
from tokenizers import Tokenizer
import delta_lab as dl
import domains as dm

FETCH, FETCH_END, EOS = 3, 4, 1


def _next(model, ids, deltas=None):
    lg = dl._logits_last(model, mx.array([ids]), deltas)
    return int(mx.argmax(lg, axis=-1)[0])


def answer(model, tok, question, registry, guided=True, max_tok=160, debug=True):
    ids = tok.encode(question).ids
    deltas, active, provenance = None, None, []
    out, i = [], 0
    while i < max_tok:
        t = _next(model, ids + out, deltas)
        if t == FETCH:
            q = []
            while len(q) < 64:
                qt = _next(model, ids + out + [FETCH] + q, deltas)
                if qt == FETCH_END:
                    break
                q.append(qt)
            query = tok.decode(q).strip()
            if debug:
                print(f"  [fetch] запрос: '{query}'", flush=True)
            hits = dm.search(registry, query, topk=1)
            if hits:
                did, score, dpath = hits[0]
                if active != did:
                    deltas = dl.load_delta(f"{dl.BASE}/{dpath}")   # swap: старая выгружена
                    active = did
                    if debug:
                        print(f"  [domain] {did} загружен (score {score:.2f}, swap)" if provenance
                              else f"  [domain] {did} загружен (score {score:.2f})", flush=True)
                provenance.append({"query": query, "domain": did, "score": round(score, 2)})
            elif debug:
                print("  [domain] не найден -> режим гипотезы (holes)", flush=True)
            continue
        if t == EOS:
            break
        out.append(t)
        i += 1
        # guided: рефлекс не созрел -> берём вопрос как запрос и идём в домен
        if guided and i == 12 and not provenance and deltas is None:
            query = question
            if debug:
                print(f"  [guided] fetch-рефлекс не возник — запрос взят из вопроса", flush=True)
            hits = dm.search(registry, query, topk=1)
            if hits:
                did, score, dpath = hits[0]
                deltas = dl.load_delta(f"{dl.BASE}/{dpath}")
                active = did
                provenance.append({"query": query, "domain": did, "score": round(score, 2), "guided": True})
                if debug:
                    print(f"  [domain] {did} загружен (score {score:.2f})", flush=True)
    return tok.decode(out).strip(), provenance


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--no-guided", action="store_true")
    a = ap.parse_args()
    tok = Tokenizer.from_file(dl.TOK)
    model, step, tag = dl.load_trunk()
    registry = dm.load()
    print(f"створ {tag} step {step}; доменов: {len(registry)}", flush=True)
    if a.demo:
        qs = ["какая ставка компенсации расходов по приказу 417-ПР?",
              "кто проводит аттестацию экспедиционного оборудования и какова её стоимость?",
              "какой срок рассмотрения обращения заявителя?"]
        for q in qs:
            print(f"\nQ: {q}", flush=True)
            t0 = time.time()
            ans, prov = answer(model, tok, q, registry, guided=not a.no_guided)
            print(f"A: {ans[:400]}", flush=True)
            print(f"   provenance: {json.dumps(prov, ensure_ascii=False)} ({time.time()-t0:.0f}s)", flush=True)
    else:
        while True:
            try:
                q = input("\nQ: ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not q:
                continue
            ans, prov = answer(model, tok, q, registry, guided=not a.no_guided)
            print(f"A: {ans[:600]}", flush=True)
            print(f"   provenance: {json.dumps(prov, ensure_ascii=False)}", flush=True)


if __name__ == "__main__":
    main()
