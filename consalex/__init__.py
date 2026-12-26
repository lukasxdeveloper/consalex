"""ConsAlex — um chatbot que aprende com texto, escrito do zero (sem API de IA).

Módulos:
    text      tokenização, normalização, divisão em frases
    bm25      índice invertido com ranking BM25
    vectors   TF-IDF esparso + word embeddings (PPMI + random indexing)
    ngram     modelo de linguagem de trigramas (Markov) para gerar texto
    langid    classificador Naive Bayes de idioma (pt/en/...)
    corpus    leitura dos arquivos de treino (.txt conhecimento, .dlg diálogo)
    trainer   monta o modelo e salva em model/
    brain     o "cérebro": recupera, pontua e escolhe/gera a resposta
    memory    memória que aprende com as mensagens do usuário
    chats     persistência dos chats em disco
    wiki      download opcional de artigos da Wikipedia
"""

__version__ = "2.0.0"
