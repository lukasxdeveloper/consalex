"""Treinador: lê o corpus e monta todos os arquivos do modelo em model/.

Saída:
  meta.json              estatísticas, data do treino, arquivos usados
  vocab.json.gz          IDF global de cada termo
  conhecimento.bin       documentos, frases e índice BM25 das frases (binário compacto)
  dialogos.json.gz       pares pergunta→respostas e índice BM25 das perguntas
  ngram-<data>.db        modelo de trigramas em SQLite (gerador de texto, consultado sob demanda)
  embeddings.json.gz     vetores de palavras (PPMI + random indexing)
  idioma.json.gz         classificador Naive Bayes de idioma
"""
import array
import itertools
import math
import os
import re
import shutil
import time
from collections import Counter
from pathlib import Path

from .bm25 import BM25
from .compact import TermStore, TextColumn
from .corpus import iter_corpus
from .decisor import Decisor, augment
from .facts import extract as extract_facts
from .spell import build_vocab
from .langid import LangID
from .ngram import NGramBuilder
from .storage import load_json, save_bin, save_json
from .text import terms

_CODE_CHARS = set("{}[];=<>_|()$#" + chr(92))   # chr(92) = barra invertida


def is_good_sentence(s, title=""):
    """Filtra lixo comum em texto da web/Wikipedia: código, fórmulas, títulos soltos, listas.
    Em seções de versão (ex.: "Project 1.5") aceita bullets um pouco mais curtos."""
    words = s.split()
    min_words = 3 if re.search(r"\d+\.\d+", title or "") else 4
    if len(words) < min_words or s.rstrip().endswith(":") or "displaystyle" in s:
        return False
    letters = sum(c.isalpha() for c in s)
    code = sum(c in _CODE_CHARS for c in s)
    return letters / len(s) > 0.6 and code / len(s) < 0.04
from .vectors import Embeddings

MODEL_FILES = ("meta.json", "vocab.json.gz", "conhecimento.bin", "dialogos.json.gz",
               "embeddings.json.gz", "idioma.json.gz")   # + ngram-<data>.db (nome em meta.json)


LANGID_SAMPLE = 4000      # frases por idioma pro detector (mais que isso não melhora e fica lento)
EMB_MAX_VOCAB = 30000     # embeddings para as N palavras mais frequentes
EMB_MAX_TOKENS = 2_500_000  # embeddings não precisam de tudo: corpus gigante treina numa amostra


def build(corpus_dir, model_dir, memory_file=None, dim=256, log=print):
    """Treina tudo numa pasta temporária ao lado de model/ e só no fim troca os arquivos.
    Se o treino cair no meio (falta de RAM, arquivo ruim), o modelo antigo continua inteiro."""
    t_start = time.time()
    final_dir = Path(model_dir)
    work = final_dir.parent / (final_dir.name + ".treinando")
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True, exist_ok=True)
    try:
        stats = _build(corpus_dir, work, memory_file, dim, log, final_dir)
        final_dir.mkdir(parents=True, exist_ok=True)
        for f in work.iterdir():
            os.replace(f, final_dir / f.name)
        # arquivos de formatos antigos / bancos de n-grama velhos (se não estiverem em uso)
        keep = {stats.get("ngram_db")}
        for old in list(final_dir.glob("ngram-*.db")) + [final_dir / "ngram.json.gz",
                                                          final_dir / "conhecimento.json.gz"]:
            if old.name not in keep and old.exists():
                try:
                    old.unlink()
                except OSError:
                    pass
    finally:
        shutil.rmtree(work, ignore_errors=True)
    if memory_file:
        _train_reranker(final_dir, memory_file, log)
    log(f"Pronto em {round(time.time() - t_start, 2)}s -> {_short(final_dir)}")
    return stats


def _train_reranker(model_dir, memory_file, log):
    # --- reranker: aprende com os 👍/👎 de data/feedback.json (precisa do modelo pronto)
    fb_path = Path(memory_file).parent / "feedback.json"
    fb = load_json(fb_path, []) or []
    if fb:
        from .brain import ConsAlex
        n = ConsAlex(model_dir).train_reranker(fb)
        log(f"Reranker treinado com {n} votos ({'ativo' if n >= 6 else 'inativo: precisa de 6+'})")


def _build(corpus_dir, model_dir, memory_file, dim, log, final_dir):
    t0 = time.time()
    corpus_dir, model_dir = Path(corpus_dir), Path(model_dir)
    log(f"Lendo corpus em {_short(corpus_dir)} ...")
    memories = [m["text"] for m in (load_json(memory_file, []) or [])] if memory_file else []

    # --- frases de conhecimento + índice BM25 (título do doc entra como contexto)
    # Corpus lido arquivo por arquivo; frases em colunas compactas (bloco UTF-8 + arrays de ints);
    # termos como ids inteiros; DF contado por documento e o conjunto do doc descartado na hora.
    s_text, s_doc, s_par = TextColumn(), array.array("I"), array.array("I")
    kidx, all_terms, df, skipped = BM25(), TermStore(), Counter(), 0
    docs, dialogues, files = [], [], []
    for rel, kind, items in iter_corpus(corpus_dir):
        files.append(rel)
        if kind == "dialogues":
            dialogues += items
            continue
        for doc in items:
            di = len(docs)
            title_terms = terms(doc["title"])
            unit = set(title_terms)
            for pi, para in enumerate(doc["paragraphs"]):
                for s in para:
                    if not is_good_sentence(s, doc["title"]):
                        skipped += 1
                        continue
                    st = terms(s)
                    s_text.append(s)
                    s_doc.append(di)
                    s_par.append(pi)
                    kidx.add(st + title_terms)
                    all_terms.append(st)
                    unit.update(st)
            df.update(unit)
            # do documento só fica o que o resto do treino usa (título, idioma, amostra)
            sample = " ".join(s for p in doc["paragraphs"][:6] for s in p)[:1500]
            docs.append({"title": doc["title"], "lang": doc["lang"], "source": doc["source"],
                         "sample": sample})
    n_sent = len(s_text)
    n_units = len(docs)
    # índice BM25 → 3 arrays contíguos já agora; o dicionário de 100 mil+ termos sai da RAM
    k_meta, k_arrays = kidx.to_arrays("k_")
    del kidx
    log(f"  {len(docs)} documentos, {n_sent} frases ({skipped} descartadas como lixo), "
        f"{all_terms.n_tokens():,} palavras".replace(",", "."))

    # --- diálogos + índice BM25 das perguntas
    # Blocos "> __nome__" são intenções especiais (ex.: __nao_entendi__): não entram na busca,
    # o cérebro usa quando precisa de uma resposta de conversa genérica.
    special = {}
    for dlg in dialogues:
        if dlg["prompts"] and all(q.startswith("__") and q.endswith("__") for q in dlg["prompts"]):
            for q in dlg["prompts"]:
                special.setdefault(dlg["lang"], {}).setdefault(q.strip("_"), []).extend(dlg["answers"])
    dialogues = [d for d in dialogues if not all(q.startswith("__") and q.endswith("__") for q in d["prompts"])]
    prompts, didx = [], BM25()
    for gi, dlg in enumerate(dialogues):
        for q in dlg["prompts"]:
            prompts.append({"q": q, "g": gi})
            qt = terms(q)
            didx.add(qt)
            all_terms.append(qt)
        for a in dlg["answers"]:
            all_terms.append(terms(a))
    log(f"  {len(dialogues)} blocos de diálogo, {len(prompts)} perguntas")
    for m in memories:
        all_terms.append(terms(m))

    # --- IDF global, por *assunto* (cada documento / bloco de diálogo / memória = 1 unidade).
    # Palavra que aparece em todo assunto ("foi", "is", "de") não diz qual é o assunto.
    for dlg in dialogues:
        df.update(set().union(*(terms(x) for x in dlg["prompts"] + dlg["answers"])))
    for m in memories:
        df.update(set(terms(m)))
    n = (n_units + len(dialogues) + len(memories)) or 1
    idf = {t: round(math.log((n + 1) / (c + 0.5)), 4) for t, c in df.items()}
    log(f"  vocabulário: {len(idf)} termos")

    # --- "palavras de pergunta", aprendidas dos dados: termos muito mais comuns nas
    # perguntas dos diálogos do que nas frases de conhecimento (quem, qual, what, oi...).
    # Na busca de conhecimento elas pesam menos, pra não abafar o assunto da pergunta.
    df_q = Counter(t for p in prompts for t in set(terms(p["q"])))
    df_k = Counter(t for ts in all_terms[:n_sent] for t in set(ts))
    nq, nk = len(prompts) or 1, n_sent or 1
    qwords = {}
    for t, c in df_q.items():
        ratio = ((c + 1) / (nq + 2)) / ((df_k[t] + 1) / (nk + 2))
        if c >= 3 and ratio > 3:
            qwords[t] = round(max(0.15, min(1.0, 3 / ratio)), 3)
    log(f"  {len(qwords)} palavras de pergunta detectadas: {', '.join(sorted(qwords)[:12])}...")

    # --- n-gramas
    log("Treinando modelo de n-gramas ...")
    # contagem com ids inteiros + despejo em SQLite (RAM limitada); trigrama visto 1 vez só é
    # podado quando o corpus é grande (o backoff pro bigrama cobre)
    ng = NGramBuilder()
    for s in s_text:
        ng.learn(s)
    for dlg in dialogues:
        for a in dlg["answers"]:
            if "{" not in a:
                ng.learn(a)
    for m in memories:
        ng.learn(m)
    n_words = all_terms.n_tokens()
    ng.min_tri = 2 if n_words > 300_000 else 1
    ngram_db = f"ngram-{int(time.time())}.db"
    ng_stats = ng.save(model_dir / ngram_db)
    log(f"  {ng_stats['tri']} contextos de trigrama, {ng_stats['bi']} de bigrama, "
        f"{ng_stats['vocab']} palavras (podados os vistos < {ng.min_tri}x; {ng.flushes} despejos pro disco)")
    del ng

    # --- embeddings
    log("Treinando word embeddings (PPMI + random indexing) ...")
    # quanto mais texto, mais ocorrências exigimos por palavra (vetor de palavra rara é ruído)
    n_tok = all_terms.n_tokens()
    min_count = 15 if n_tok > 500_000 else 5 if n_tok > 100_000 else 2
    emb_sents = all_terms
    if n_tok > EMB_MAX_TOKENS:
        step = n_tok // EMB_MAX_TOKENS + 1
        emb_sents = all_terms[::step]
        log(f"  corpus grande: embeddings numa amostra de 1 a cada {step} frases")
    emb = Embeddings.train(emb_sents, dim=dim, window=5, min_count=min_count, nnz=10,
                           max_vocab=EMB_MAX_VOCAB, max_context=6000)
    log(f"  {len(emb)} vetores de {dim} dimensões")

    # --- idioma
    log("Treinando detector de idioma ...")
    lid = LangID()
    by_lang, imported = {}, {}
    for sid, di in enumerate(s_doc):            # só índices (o texto sai do bloco na hora)
        doc = docs[di]
        # importados podem estar na pasta de idioma errada: só entram se não houver outro texto
        bucket = imported if "/importados/" in doc["source"] else by_lang
        bucket.setdefault(doc["lang"], array.array("I")).append(sid)
    for lang, sids in imported.items():
        by_lang.setdefault(lang, sids)
    for lang, sids in by_lang.items():
        step = max(1, len(sids) // LANGID_SAMPLE)
        for sid in sids[::step]:
            lid.learn(s_text[sid], lang)
    for dlg in dialogues:
        for txt in dlg["prompts"] + dlg["answers"]:
            lid.learn(txt, dlg["lang"])

    # Idioma por documento: a pasta é o palpite inicial, mas um arquivo grande pode misturar
    # idiomas (ex.: texto de 15 MB com seções em pt e en). Se o detector tem certeza, corrige.
    relabeled = 0
    for d in docs:
        sample = d.pop("sample", "")
        if len(sample) > 200:
            lang, conf = lid.predict(sample)
            if conf > 0.95 and lang != d["lang"]:
                d["lang"] = lang
                relabeled += 1
    if relabeled:
        log(f"  {relabeled} documentos com idioma corrigido pelo detector")

    # --- salvar
    model_dir.mkdir(parents=True, exist_ok=True)
    doc_meta = [{"title": d["title"], "lang": d["lang"], "source": d["source"]} for d in docs]
    save_json(model_dir / "vocab.json.gz", {"idf": idf, "n": n, "qwords": qwords})
    # conhecimento em binário compacto: textos num bloco UTF-8 + offsets, BM25 em 5 arrays
    blob, offs = s_text.arrays
    save_bin(model_dir / "conhecimento.bin", {"docs": doc_meta, "bm25": k_meta},
             {"s_blob": blob, "s_offs": offs, "s_d": s_doc, "s_p": s_par, **k_arrays})
    del k_arrays
    save_json(model_dir / "dialogos.json.gz",
              {"dialogues": dialogues, "prompts": prompts, "bm25": didx.to_dict(), "special": special})
    save_json(model_dir / "embeddings.json.gz", emb.to_dict())
    save_json(model_dir / "idioma.json.gz", lid.to_dict())

    # --- vocabulário pra correção ortográfica (forma escrita mais comum + frequência)
    log("Montando vocabulário da correção ortográfica ...")
    spell_texts = itertools.chain(s_text, (d["title"] for d in docs),
                                  (x for dlg in dialogues for x in dlg["prompts"] + dlg["answers"]))
    spell_vocab = build_vocab(spell_texts)
    save_json(model_dir / "ortografia.json.gz", spell_vocab)
    log(f"  {len(spell_vocab)} palavras")

    # --- base de fatos: triplas (sujeito, relação, objeto) extraídas das frases
    log("Extraindo fatos (sujeito, relação, objeto) ...")
    facts = []
    for sid, (t, di) in enumerate(zip(s_text, s_doc)):
        for subj, rel, obj in extract_facts(t, docs[di]["title"]):
            facts.append([subj, rel, obj, sid])
    save_json(model_dir / "fatos.json.gz", {"facts": facts})
    fact_counts = dict(Counter(f[1] for f in facts))
    log(f"  {len(facts)} fatos: {fact_counts}")

    # --- decisor (estilo Jev): exemplos de corpus/decisoes/*.tsv + aumento com o próprio corpus
    examples = Decisor.load_examples(corpus_dir / "decisoes")
    decisor_info = {}
    if examples:
        log("Treinando o decisor (intenção / reação) ...")
        if "intencao" in examples:
            examples["intencao"] = augment(examples["intencao"], [d["title"] for d in docs],
                                           [p["q"] for p in prompts])
        dec = Decisor.train(examples, epochs=30, lr=0.2, l2=1e-2)
        save_json(model_dir / "decisor.json.gz", dec.to_dict())
        decisor_info = {f: len(v) for f, v in examples.items()}
        log(f"  decisor: {decisor_info}")
    stats = {"trained_at": time.time(), "seconds": round(time.time() - t0, 2),
             "files": files, "docs": len(docs), "sentences": n_sent,
             "dialogues": len(dialogues), "prompts": len(prompts), "vocab": len(idf),
             "embeddings": len(emb), "decisor": decisor_info, "fatos": len(facts), "qwords": len(qwords), "trigram_contexts": ng_stats["tri"], "ngram_db": ngram_db, "memories": len(memories),
             "langs": dict(Counter(d["lang"] for d in docs))}
    save_json(model_dir / "meta.json", stats)
    return stats


def _short(p):
    """Caminho pro log sem a pasta do usuário (log não mostra nome/usuário do Windows)."""
    p = str(p)
    home = str(Path.home())
    return "~" + p[len(home):] if p.lower().startswith(home.lower()) else p
