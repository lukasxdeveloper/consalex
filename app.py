"""ConsAlex — interface (Tkinter; arrastar arquivos via tkdnd se instalado, senão WinAPI).

    python app.py        (ou ConsAlex.exe)

Esquerda: lista de chats.
Aba Chat: conversa em bolhas, 👍/👎 em cada resposta (ele aprende com o voto), sugestões,
          e dá pra soltar um arquivo direto no chat: ele lê, treina e comenta ali mesmo.
Aba Treinamento: soltar/adicionar arquivos, Wikipedia, o que ele sabe (com delta) e o comentário.
Atalhos: Ctrl+N novo chat · Ctrl+O adicionar arquivos · Ctrl+T treinar · Esc limpa a caixa.
"""
import os
import subprocess
import sys
import threading
import time
import tkinter as tk
from tkinter import filedialog, messagebox, simpledialog, ttk

from consalex import importer, summary, trainer, wiki
from consalex.agent import Agent, extract_app_name
from consalex.brain import ConsAlex
from consalex.chats import ChatStore
from consalex.dnd import enable_drop, make_root
from consalex.feedback import Feedback
from consalex.memory import Memory
from consalex.paths import app_root, ensure_layout
from consalex.storage import load_json, save_json

ROOT = ensure_layout(app_root())
CORPUS = ROOT / "corpus"
MODEL = ROOT / "model"
DATA = ROOT / "data"

C = {"bg": "#14161b", "side": "#1b1e25", "panel": "#20242d", "input": "#272c37", "text": "#e7e9ee",
     "muted": "#8c93a3", "accent": "#f4a83a", "user": "#6ea8ff", "bot": "#4fd18b", "sel": "#2f3644",
     "good": "#4fd18b", "bad": "#ff7b7b", "drop": "#1d2230", "ububble": "#26344d", "bbubble": "#20252f",
     "chip": "#232833"}
FONT = ("Segoe UI", 10)
SYSTEM_SOURCES = {"sistema", "treinamento", "embeddings", "memoria", "carregando"}

HELP = """Comandos:
/ensinar pergunta = resposta   ensina um par novo (vale na hora e é salvo no corpus)
/similares palavra             palavras parecidas segundo os embeddings
/criativo [tema]               gera uma frase nova com o modelo de trigramas
/memoria                       mostra o que eu lembro de você
/esquecer                      apaga a memória
/stats                         números do modelo treinado
/decidir texto                 mostra a decisão tipada do decisor (intenção, reação, confiança)
/decisao rótulo = texto        ensina o decisor (rótulos: conversa, pergunta, calcular, data_hora,
                               comparar, resumir, aprender, memoria) — vale no próximo treino
Agente: "quanto é 12 vezes 8", "quantos dias faltam pro natal", "compare marte e júpiter",
"resume o artigo sobre pelé", "aprende sobre xadrez", "o que você lembra de mim".
Dica: arraste um .txt/.html/.md direto aqui no chat que eu leio, aprendo e comento.
👍/👎 nas minhas respostas me ensinam o que foi bom ou ruim."""

STATS = [("files", "Arquivos no corpus"), ("docs", "Documentos"), ("sentences", "Frases de conhecimento"),
         ("prompts", "Perguntas de diálogo"), ("vocab", "Palavras no vocabulário"),
         ("embeddings", "Vetores de palavras"), ("trigram_contexts", "Contextos de trigrama"),
         ("qwords", "Palavras de pergunta"), ("memories", "Memórias usadas")]


TRAIN_LOG = DATA / "treino.log"


def train_in_subprocess(log):
    """Treina num processo separado (o mesmo programa com --treinar).
    O pico de memória do treino fica nesse processo e volta inteiro pro Windows quando ele
    termina; a janela não soma o treino com o cérebro que ela já tem carregado."""
    if getattr(sys, "frozen", False):
        cmd = [sys.executable, "--treinar"]
    else:
        cmd = [sys.executable, str(ROOT / "app.py"), "--treinar"]
    TRAIN_LOG.write_text("", encoding="utf-8")
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    proc = subprocess.Popen(cmd, cwd=str(ROOT), creationflags=flags,
                            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    seen = 0
    while True:
        done = proc.poll() is not None
        lines = TRAIN_LOG.read_text(encoding="utf-8", errors="replace").splitlines()
        for line in lines[seen:]:
            log(line)
        seen = len(lines)
        if done:
            break
        time.sleep(0.3)
    if proc.returncode != 0:
        raise RuntimeError("o treino falhou: " + (lines[-1] if lines else f"código {proc.returncode}"))


def train_headless():
    """Modo `--treinar`: sem janela, escreve o progresso em data/treino.log."""
    with open(TRAIN_LOG, "a", encoding="utf-8") as f:
        def log(m):
            f.write(m + "\n")
            f.flush()
        try:
            trainer.build(CORPUS, MODEL, DATA / "memoria.json", log=log)
        except Exception as e:
            log(f"ERRO: {e}")
            raise SystemExit(1)


def fmt_time(ts, full=False):
    return time.strftime("%d/%m/%Y %H:%M" if full else "%H:%M", time.localtime(ts))


def stat_value(meta, key):
    v = meta.get(key, 0)
    return len(v) if isinstance(v, list) else v


class AgentCursor:
    """O "mouse" do agente: uma seta amarela que voa até o botão que ele vai usar e pisca no clique.
    É uma janelinha sem borda, sempre por cima, com fundo transparente (Windows: -transparentcolor)."""
    KEY = "#ff00fe"
    YELLOW = "#ffd21f"

    def __init__(self, root):
        self.root = root
        self.win = None
        self.x = self.y = None
        self._hide_job = None

    def _ensure(self):
        if self.win is not None and self.win.winfo_exists():
            return
        w = tk.Toplevel(self.root)
        w.overrideredirect(True)
        w.attributes("-topmost", True)
        w.configure(bg=self.KEY)
        try:
            w.attributes("-transparentcolor", self.KEY)
        except tk.TclError:
            pass
        k = max(1.0, self.root.winfo_fpixels("1i") / 96)
        size = int(44 * k)
        c = tk.Canvas(w, width=size, height=size, bg=self.KEY, highlightthickness=0)
        c.pack()
        s = size / 44
        pts = [3, 3, 3, 33, 11, 25, 17, 39, 23, 36, 17, 23, 28, 23]
        self.ring = c.create_oval(0, 0, 0, 0, outline=self.YELLOW, width=max(2, int(3 * s)), state="hidden")
        c.create_polygon([p * s for p in pts], fill=self.YELLOW, outline="#111", width=max(1, int(2 * s)))
        self.canvas, self.size, self.scale = c, size, s
        self.win = w

    def _place(self, x, y):
        self.win.geometry(f"+{int(x)}+{int(y)}")
        self.x, self.y = x, y

    def move_to(self, widget, then=None, dur=550, dx=0.5, dy=0.5):
        """Anima até o meio do widget (ou do ponto relativo dx/dy) e depois chama `then`."""
        self._ensure()
        if self._hide_job:
            self.root.after_cancel(self._hide_job)
            self._hide_job = None
        self.win.deiconify()
        self.root.update_idletasks()
        tx = widget.winfo_rootx() + int(widget.winfo_width() * dx)
        ty = widget.winfo_rooty() + int(widget.winfo_height() * dy)
        if self.x is None:
            self._place(self.root.winfo_rootx() + self.root.winfo_width() // 2,
                        self.root.winfo_rooty() + self.root.winfo_height() // 2)
        sx, sy, steps = self.x, self.y, max(1, dur // 16)

        def step(i=1):
            t = i / steps
            e = t * t * (3 - 2 * t)                 # ease-in-out
            self._place(sx + (tx - sx) * e, sy + (ty - sy) * e)
            if i < steps:
                self.root.after(16, step, i + 1)
            elif then:
                self.root.after(80, then)
        step()

    def click(self, widget=None, then=None):
        """Efeito de clique: anel amarelo + o widget pisca amarelo."""
        self._ensure()
        r = self.size * 0.42
        self.canvas.coords(self.ring, 3 * self.scale - r / 2, 3 * self.scale - r / 2,
                           3 * self.scale + r / 2, 3 * self.scale + r / 2)
        self.canvas.itemconfigure(self.ring, state="normal")
        orig = None
        if widget is not None:
            try:
                orig = widget.cget("bg")
                widget.configure(bg=self.YELLOW)
            except tk.TclError:
                orig = None

        def done():
            self.canvas.itemconfigure(self.ring, state="hidden")
            if orig is not None and widget.winfo_exists():
                widget.configure(bg=orig)
            if then:
                then()
        self.root.after(220, done)

    def hide(self, delay=900):
        if self.win is None:
            return
        if self._hide_job:
            self.root.after_cancel(self._hide_job)
        self._hide_job = self.root.after(delay, lambda: self.win.withdraw() if self.win else None)


class App:
    def __init__(self, root, dnd_mode=None):
        self.root = root
        self.store = ChatStore(DATA / "chats")
        self.config = load_json(DATA / "config.json", {}) or {}
        self.agent_on = self.config.get("agente", True)
        self.memory = Memory(DATA / "memoria.json")
        self.memory.cleanup()                 # tira perguntas/pedidos gravados por versões antigas
        self.feedback = Feedback(DATA / "feedback.json")
        self.brain = ConsAlex(MODEL, self.memory, CORPUS, feedback=self.feedback, autoload=False)
        self.loading = True
        self.chat = None
        self.chat_ids = []
        self.training = False
        self.jobs = []                    # treinos esperando a vez
        self.last_comment = ""
        self.last_keywords = []
        self._bubble_labels = []
        self._style()
        self._build_ui()
        self.cursor = AgentCursor(self.root)
        self.refresh_list()
        chats = self.store.list()
        self.open_chat(chats[0] if chats else self.store.create())
        self.refresh_imported()
        self.drop_mode = enable_drop(self.root, self.on_drop, self.show_drop_overlay, self.hide_drop_overlay,
                                     widgets=[self.text, self.entry, self.drop_zone, self.tree])
        hint = {"tkdnd": "arraste arquivos em qualquer lugar da janela",
                "winapi": "arraste arquivos pra janela (modo simples)"}
        self.drop_hint.configure(text=hint.get(self.drop_mode, "arrastar indisponível — clique para escolher"))
        self._bind_keys()
        self.set_status("Carregando o cérebro…")
        threading.Thread(target=self._load_brain, daemon=True).start()

    # ------------------------------------------------------------ carga ---
    def _load_brain(self):
        brain = ConsAlex(MODEL, self.memory, CORPUS, feedback=self.feedback)
        self.root.after(0, self._brain_loaded, brain)

    def _brain_loaded(self, brain):
        self.brain = brain
        self.loading = False
        if not brain.ready:
            self.set_status("Sem modelo ainda — treinando pela primeira vez…")
            self.train()
            return
        self.set_status(self._model_summary())
        self.update_stats({})
        self.refresh_suggestions()

    # ------------------------------------------------------------ estilo ---
    def _style(self):
        st = ttk.Style(self.root)
        st.theme_use("clam")
        st.configure("TNotebook", background=C["bg"], borderwidth=0)
        st.configure("TNotebook.Tab", background=C["panel"], foreground=C["muted"], padding=(16, 7),
                     font=("Segoe UI", 10, "bold"), borderwidth=0)
        st.map("TNotebook.Tab", background=[("selected", C["input"])], foreground=[("selected", C["accent"])])
        st.configure("Treeview", background=C["panel"], fieldbackground=C["panel"], foreground=C["text"],
                     rowheight=24, borderwidth=0, font=("Segoe UI", 9))
        st.configure("Treeview.Heading", background=C["input"], foreground=C["muted"], borderwidth=0,
                     font=("Segoe UI", 9, "bold"))
        st.map("Treeview", background=[("selected", C["sel"])])
        st.configure("Horizontal.TProgressbar", background=C["accent"], troughcolor=C["panel"], borderwidth=0)
        st.configure("TCheckbutton", background=C["bg"], foreground=C["text"], font=FONT)
        st.map("TCheckbutton", background=[("active", C["bg"])])

    def _btn(self, parent, text, cmd, accent=False, small=False, bg=None):
        return tk.Button(parent, text=text, command=cmd, relief="flat", bd=0, cursor="hand2",
                         bg=C["accent"] if accent else (bg or C["panel"]), fg="#111" if accent else C["text"],
                         activebackground=C["sel"], activeforeground=C["text"],
                         font=("Segoe UI", 9) if small else FONT, padx=8 if small else 10, pady=3 if small else 6)

    def _label(self, parent, text="", size=10, color="text", bold=False, bg="bg", **kw):
        return tk.Label(parent, text=text, bg=C.get(bg, bg), fg=C.get(color, color),
                        font=("Segoe UI", size, "bold" if bold else "normal"), **kw)

    @staticmethod
    def _set_text(widget, text):
        widget.configure(state="normal")
        widget.delete("1.0", "end")
        widget.insert("end", text)
        widget.configure(state="disabled")

    def _bind_keys(self):
        r = self.root
        r.bind_all("<Control-n>", lambda e: self.new_chat())
        r.bind_all("<Control-o>", lambda e: self.pick_files())
        r.bind_all("<Control-t>", lambda e: self.train())
        self.entry.bind("<Escape>", lambda e: self.entry.delete("1.0", "end"))

    # ---------------------------------------------------------------- UI ---
    def _build_ui(self):
        r = self.root
        r.title("ConsAlex")
        self.k = k = max(1.0, r.winfo_fpixels("1i") / 96)   # fator de escala da tela
        r.geometry(f"{int(1240 * k)}x{int(820 * k)}")
        r.minsize(int(980 * k), int(620 * k))
        r.configure(bg=C["bg"])
        r.columnconfigure(1, weight=1)
        r.rowconfigure(0, weight=1)
        self._build_sidebar()
        self.tabs = ttk.Notebook(r)
        self.tabs.grid(row=0, column=1, sticky="nsew", padx=(8, 12), pady=10)
        self.chat_tab = tk.Frame(self.tabs, bg=C["bg"])
        self.train_tab = tk.Frame(self.tabs, bg=C["bg"])
        self.tabs.add(self.chat_tab, text="  Chat  ")
        self.tabs.add(self.train_tab, text="  Treinamento  ")
        self._build_chat_tab(self.chat_tab)
        self._build_train_tab(self.train_tab)
        # camada "solte aqui" que aparece quando um arquivo passa por cima da janela
        self.overlay = tk.Frame(r, bg=C["accent"])
        inner = tk.Frame(self.overlay, bg=C["drop"])
        inner.place(relx=0.5, rely=0.5, anchor="center", relwidth=0.985, relheight=0.975)
        self._label(inner, "⇩", 48, "accent", True, "drop").pack(expand=True, side="top", anchor="s")
        self.overlay_lbl = self._label(inner, "", 18, "accent", True, "drop")
        self.overlay_lbl.pack(side="top")
        self._label(inner, ".txt · .html · .md · .dlg", 11, "muted", bg="drop").pack(expand=True, side="top",
                                                                                     anchor="n", pady=8)

    def _build_sidebar(self):
        side = tk.Frame(self.root, bg=C["side"], width=int(250 * self.k))
        side.grid(row=0, column=0, sticky="ns")
        side.grid_propagate(False)
        side.rowconfigure(2, weight=1)
        side.columnconfigure(0, weight=1)
        self._label(side, "ConsAlex", 16, "accent", True, "side", anchor="w").grid(
            row=0, column=0, sticky="ew", padx=14, pady=(14, 4))
        self._btn(side, "+  Novo chat", self.new_chat, accent=True).grid(row=1, column=0, sticky="ew",
                                                                          padx=12, pady=6)
        self.listbox = tk.Listbox(side, bg=C["side"], fg=C["text"], selectbackground=C["sel"],
                                  selectforeground=C["text"], relief="flat", bd=0, highlightthickness=0,
                                  font=FONT, activestyle="none")
        self.listbox.grid(row=2, column=0, sticky="nsew", padx=8)
        self.listbox.bind("<<ListboxSelect>>", self._on_select)
        row = tk.Frame(side, bg=C["side"])
        row.grid(row=3, column=0, sticky="ew", padx=12, pady=6)
        row.columnconfigure((0, 1), weight=1)
        self._btn(row, "Renomear", self.rename_chat).grid(row=0, column=0, sticky="ew", padx=(0, 3))
        self._btn(row, "Apagar", self.delete_chat).grid(row=0, column=1, sticky="ew", padx=(3, 0))
        tk.Frame(side, bg=C["sel"], height=1).grid(row=4, column=0, sticky="ew", padx=12, pady=6)
        self.side_progress = ttk.Progressbar(side, mode="indeterminate", style="Horizontal.TProgressbar")
        self.side_progress.grid(row=5, column=0, sticky="ew", padx=12)
        self.side_progress.grid_remove()
        self.status = self._label(side, "", 8, "muted", bg="side", justify="left", anchor="w",
                                  wraplength=int(225 * self.k))
        self.status.grid(row=6, column=0, sticky="ew", padx=12, pady=(4, 12))

    def _build_chat_tab(self, main):
        main.columnconfigure(0, weight=1)
        main.rowconfigure(1, weight=1)
        info = tk.Frame(main, bg=C["panel"])
        info.grid(row=0, column=0, sticky="ew", pady=(10, 6))
        info.columnconfigure(0, weight=1)
        self.title_lbl = self._label(info, "", 13, bold=True, bg="panel", anchor="w")
        self.title_lbl.grid(row=0, column=0, sticky="ew", padx=12, pady=(8, 0))
        self.info_lbl = self._label(info, "", 9, "muted", bg="panel", anchor="w", justify="left",
                                    wraplength=int(820 * self.k))
        self.info_lbl.grid(row=1, column=0, sticky="ew", padx=12, pady=(2, 8))

        conv = tk.Frame(main, bg=C["bg"])
        conv.grid(row=1, column=0, sticky="nsew")
        conv.columnconfigure(0, weight=1)
        conv.rowconfigure(0, weight=1)
        # a conversa é um Text com "janelas" embutidas: cada mensagem é uma bolha (Frame+Labels)
        self.text = tk.Text(conv, bg=C["bg"], relief="flat", bd=0, wrap="none", padx=6, pady=6,
                            highlightthickness=0, state="disabled", cursor="arrow")
        self.text.grid(row=0, column=0, sticky="nsew")
        sb = ttk.Scrollbar(conv, command=self.text.yview)
        sb.grid(row=0, column=1, sticky="ns")
        self.text.configure(yscrollcommand=sb.set)
        self.text.tag_configure("right", justify="right")
        self.text.tag_configure("left", justify="left")
        self.text.bind("<Configure>", self._on_resize)
        self.menu = tk.Menu(self.root, tearoff=0)

        self.sugg_bar = tk.Frame(main, bg=C["bg"])
        self.sugg_bar.grid(row=2, column=0, sticky="ew", pady=(6, 0))

        box = tk.Frame(main, bg=C["input"])
        box.grid(row=3, column=0, sticky="ew", pady=(6, 2))
        box.columnconfigure(0, weight=1)
        self.entry = tk.Text(box, height=3, bg=C["input"], fg=C["text"], insertbackground=C["text"],
                             relief="flat", bd=0, wrap="word", font=("Segoe UI", 11), padx=10, pady=8,
                             highlightthickness=0)
        self.entry.grid(row=0, column=0, sticky="ew")
        self.entry.bind("<Return>", self._on_enter)
        self.agent_btn = tk.Button(box, command=self.toggle_agent, relief="flat", bd=0, cursor="hand2",
                                   font=("Segoe UI", 9, "bold"), padx=10, pady=6, width=9)
        self.agent_btn.grid(row=0, column=1, padx=(8, 0), pady=8, sticky="ns")
        btns = tk.Frame(box, bg=C["input"])
        btns.grid(row=0, column=2, padx=8, pady=8)
        self._btn(btns, "Enviar", self.send, accent=True).pack(fill="x")
        self.attach_btn = self._btn(btns, "📎 Arquivo", self.pick_files, small=True, bg=C["input"])
        self.attach_btn.pack(fill="x", pady=(4, 0))
        self._paint_agent_btn()
        self.entry.focus_set()

    def _build_train_tab(self, tab):
        tab.columnconfigure(0, weight=3)
        tab.columnconfigure(1, weight=2)
        tab.rowconfigure(0, weight=1)
        left = tk.Frame(tab, bg=C["bg"])
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 8), pady=10)
        left.columnconfigure(0, weight=1)
        left.rowconfigure(3, weight=1)
        left.rowconfigure(5, weight=1)

        drop = tk.Frame(left, bg=C["drop"], highlightthickness=2, highlightbackground=C["accent"],
                        cursor="hand2", height=int(140 * self.k))
        drop.grid(row=0, column=0, sticky="ew")
        drop.grid_propagate(False)
        drop.columnconfigure(0, weight=1)
        drop.rowconfigure((0, 3), weight=1)
        big = self._label(drop, "⇩  Solte arquivos aqui para eu aprender", 15, "accent", True, "drop")
        big.grid(row=1, column=0)
        fmt = self._label(drop, ".txt  ·  .html / .htm  ·  .md  ·  .dlg (diálogos)   —   ou clique", 10,
                          "text", bg="drop")
        fmt.grid(row=2, column=0)
        self.drop_hint = self._label(drop, "", 9, "muted", bg="drop")
        self.drop_hint.grid(row=3, column=0, sticky="n", pady=(2, 0))
        for w in (drop, big, fmt, self.drop_hint):
            w.bind("<Button-1>", lambda e: self.pick_files())
        self.drop_zone = drop

        bar = tk.Frame(left, bg=C["bg"])
        bar.grid(row=1, column=0, sticky="ew", pady=8)
        self._btn(bar, "Adicionar arquivos…", self.pick_files).pack(side="left")
        self.wiki_btn = self._btn(bar, "Baixar da Wikipedia…", self.wiki_dialog)
        self.wiki_btn.pack(side="left", padx=6)
        self._btn(bar, "Treinar agora", self.train, accent=True).pack(side="left")
        self.auto_train = tk.BooleanVar(value=True)
        ttk.Checkbutton(bar, text="treinar sozinho ao importar", variable=self.auto_train).pack(side="left", padx=10)
        self.progress = ttk.Progressbar(left, mode="indeterminate", style="Horizontal.TProgressbar")
        self.progress.grid(row=2, column=0, sticky="ew", pady=(0, 8))

        tree_box = tk.Frame(left, bg=C["bg"])
        tree_box.grid(row=3, column=0, sticky="nsew")
        tree_box.columnconfigure(0, weight=1)
        tree_box.rowconfigure(1, weight=1)
        head = tk.Frame(tree_box, bg=C["bg"])
        head.grid(row=0, column=0, columnspan=2, sticky="ew")
        self._label(head, "Arquivos que você me deu", 11, bold=True).pack(side="left")
        self._btn(head, "Abrir pasta", lambda: os.startfile(CORPUS)).pack(side="right")
        self._btn(head, "Remover", self.remove_selected).pack(side="right", padx=6)
        cols = ("arquivo", "idioma", "tipo", "frases", "data")
        self.tree = ttk.Treeview(tree_box, columns=cols, show="headings", height=7)
        for c, w in zip(cols, (300, 60, 100, 60, 120)):
            self.tree.heading(c, text=c.capitalize())
            self.tree.column(c, width=w, anchor="w" if c == "arquivo" else "center")
        self.tree.grid(row=1, column=0, sticky="nsew", pady=(4, 0))
        tsb = ttk.Scrollbar(tree_box, command=self.tree.yview)
        tsb.grid(row=1, column=1, sticky="ns", pady=(4, 0))
        self.tree.configure(yscrollcommand=tsb.set)
        self.tree.bind("<<TreeviewSelect>>", self._on_tree_select)

        self._label(left, "Log do treino", 11, bold=True, anchor="w").grid(row=4, column=0, sticky="ew",
                                                                          pady=(10, 2))
        self.log = tk.Text(left, bg=C["panel"], fg=C["muted"], relief="flat", bd=0, wrap="word", height=7,
                           font=("Consolas", 9), padx=10, pady=6, highlightthickness=0, state="disabled")
        self.log.grid(row=5, column=0, sticky="nsew")

        right = tk.Frame(tab, bg=C["panel"])
        right.grid(row=0, column=1, sticky="nsew", pady=10)
        right.columnconfigure(0, weight=1)
        right.rowconfigure(4, weight=1)
        self._label(right, "O que eu sei", 13, "accent", True, "panel", anchor="w").grid(
            row=0, column=0, sticky="ew", padx=14, pady=(12, 4))
        grid = tk.Frame(right, bg=C["panel"])
        grid.grid(row=1, column=0, sticky="ew", padx=14)
        grid.columnconfigure(0, weight=1)
        self.stat_labels = {}
        for i, (key, name) in enumerate(STATS):
            self._label(grid, name, 9, "muted", bg="panel", anchor="w").grid(row=i, column=0, sticky="ew", pady=1)
            val = self._label(grid, "…", 11, bold=True, bg="panel", anchor="e")
            val.grid(row=i, column=1, sticky="e", padx=(10, 6))
            delta = self._label(grid, "", 9, "good", bg="panel", anchor="w", width=8)
            delta.grid(row=i, column=2, sticky="w")
            self.stat_labels[key] = (val, delta)
        self.trained_lbl = self._label(right, "", 8, "muted", bg="panel", anchor="w", justify="left",
                                       wraplength=int(380 * self.k))
        self.trained_lbl.grid(row=2, column=0, sticky="ew", padx=14, pady=(4, 8))
        self._label(right, "ConsAlex comenta", 12, "bot", True, "panel", anchor="w").grid(
            row=3, column=0, sticky="ew", padx=14, pady=(6, 0))
        self.comment_box = tk.Text(right, bg=C["input"], fg=C["text"], relief="flat", bd=0, wrap="word",
                                   height=10, font=("Segoe UI", 10), padx=10, pady=8, highlightthickness=0,
                                   state="disabled", cursor="arrow")
        self.comment_box.grid(row=4, column=0, sticky="nsew", padx=14, pady=6)
        self._set_text(self.comment_box, "Me dê um arquivo e eu conto o que entendi dele.")
        cbar = tk.Frame(right, bg=C["panel"])
        cbar.grid(row=5, column=0, sticky="ew", padx=14, pady=(0, 12))
        self._btn(cbar, "Levar pro chat", self.comment_to_chat).pack(side="left")
        self._btn(cbar, "Outra frase minha", self.another_sentence).pack(side="left", padx=6)

    # -------------------------------------------------------- overlay ---
    def show_drop_overlay(self):
        where = "no chat" if self.tabs.select() == str(self.chat_tab) else "no treinamento"
        self.overlay_lbl.configure(text=f"Solte pra eu aprender ({where})")
        self.overlay.place(in_=self.tabs, relx=0, rely=0, relwidth=1, relheight=1)
        self.overlay.lift()

    def hide_drop_overlay(self):
        self.overlay.place_forget()

    # ------------------------------------------------------------ chats ---
    def refresh_list(self):
        chats = self.store.list()
        self.chat_ids = [c["id"] for c in chats]
        self.listbox.delete(0, "end")
        for c in chats:
            self.listbox.insert("end", "  " + c["title"])
        if self.chat and self.chat["id"] in self.chat_ids:
            i = self.chat_ids.index(self.chat["id"])
            self.listbox.selection_clear(0, "end")
            self.listbox.selection_set(i)

    def _on_select(self, _):
        sel = self.listbox.curselection()
        if sel and (not self.chat or self.chat_ids[sel[0]] != self.chat["id"]):
            self.open_chat(self.store.load(self.chat_ids[sel[0]]))
            self.tabs.select(self.chat_tab)

    def open_chat(self, chat):
        self.chat = chat
        self._clear_conversation()
        if not chat["messages"]:
            self._render({"role": "bot", "ts": time.time(), "meta": {},
                          "text": "Oi! Eu sou o ConsAlex. Aprendo com textos, não com if/else.\n"
                                  "Pergunte algo, clique numa sugestão aqui embaixo, ou arraste um arquivo "
                                  "pra cá que eu leio e aprendo. /ajuda mostra os comandos."}, index=None)
        for i, m in enumerate(chat["messages"]):
            self._render(m, index=i)
        self.update_info()
        self.refresh_list()

    def new_chat(self):
        self.open_chat(self.store.create())
        self.tabs.select(self.chat_tab)
        self.refresh_suggestions()
        self.entry.focus_set()

    def rename_chat(self):
        name = simpledialog.askstring("Renomear", "Novo nome do chat:", initialvalue=self.chat["title"],
                                      parent=self.root)
        if name and name.strip():
            self.chat["title"] = name.strip()[:60]
            self.store.save(self.chat)
            self.update_info()
            self.refresh_list()

    def delete_chat(self):
        if not messagebox.askyesno("Apagar", f"Apagar o chat '{self.chat['title']}'?", parent=self.root):
            return
        self.store.delete(self.chat["id"])
        chats = self.store.list()
        self.chat = None
        self.open_chat(chats[0] if chats else self.store.create())

    def update_info(self):
        c = self.chat
        self.title_lbl.configure(text=c["title"])
        n = len(c["messages"])
        know = sorted(c["knowledge"].items(), key=lambda kv: -kv[1])[:6]
        know_s = ", ".join(f"{k} ({v})" for k, v in know) or "nenhum ainda"
        src = " · ".join(f"{k}: {v}" for k, v in sorted(c["sources"].items())) or "—"
        votes = [m["meta"].get("vote") for m in c["messages"] if m.get("meta", {}).get("vote")]
        vote_s = f"   ·   👍 {votes.count(1)}  👎 {votes.count(-1)}" if votes else ""
        self.info_lbl.configure(text=f"Criado em {fmt_time(c['created'], True)}   ·   {n} mensagens   ·   "
                                     f"fontes: {src}{vote_s}\nConhecimento usado: {know_s}")

    # ------------------------------------------------------ bolhas ---
    def _clear_conversation(self):
        self.text.configure(state="normal")
        for child in self.text.winfo_children():
            child.destroy()
        self.text.delete("1.0", "end")
        self.text.configure(state="disabled")
        self._bubble_labels = []

    def _wrap(self):
        return max(250, int(self.text.winfo_width() * 0.72))

    def _on_resize(self, _event):
        if getattr(self, "_resize_job", None):
            self.root.after_cancel(self._resize_job)
        self._resize_job = self.root.after(80, self._rewrap)

    def _rewrap(self):
        w = self._wrap()
        for lbl in self._bubble_labels:
            if lbl.winfo_exists():
                lbl.configure(wraplength=w)

    def _scroll(self, event):
        self.text.yview_scroll(int(-event.delta / 120) * 3, "units")
        return "break"

    def _copy_menu(self, event, text, agent=None):
        self.menu.delete(0, "end")
        self.menu.add_command(label="Copiar", command=lambda: (self.root.clipboard_clear(),
                                                               self.root.clipboard_append(text)))
        if agent:
            info = (f"Intenção: {agent.get('intencao')} (confiança {agent.get('confianca', 0):.2f})\n"
                    f"Ferramenta: {agent.get('ferramenta')}\n\nPassos:\n"
                    + "\n".join(f"• {p}" for p in agent.get("passos", [])))
            self.menu.add_command(label="Ver passos do agente",
                                  command=lambda: messagebox.showinfo("Agente", info, parent=self.root))
        self.menu.tk_popup(event.x_root, event.y_root)

    def _render(self, m, index=None):
        """Desenha uma mensagem como bolha. index = posição em chat['messages'] (pra votar)."""
        user = m["role"] == "user"
        meta = m.get("meta") or {}
        bubble_bg = C["ububble"] if user else C["bbubble"]
        row = tk.Frame(self.text, bg=C["bg"])
        bubble = tk.Frame(row, bg=bubble_bg, padx=12, pady=8)
        bubble.pack(anchor="e" if user else "w")
        head = tk.Frame(bubble, bg=bubble_bg)
        head.pack(fill="x")
        tk.Label(head, text="Você" if user else "ConsAlex", bg=bubble_bg, fg=C["user"] if user else C["bot"],
                 font=("Segoe UI", 9, "bold")).pack(side="left")
        tk.Label(head, text="  " + fmt_time(m["ts"]), bg=bubble_bg, fg=C["muted"],
                 font=("Segoe UI", 8)).pack(side="left")
        if meta.get("correcao"):
            tk.Label(bubble, text=f"você quis dizer: “{meta['correcao']}”?", bg=bubble_bg, fg=C["muted"],
                     font=("Segoe UI", 9, "italic"), justify="left", anchor="w").pack(anchor="w", pady=(2, 0))
        body = tk.Label(bubble, text=m["text"], bg=bubble_bg, fg=C["text"], font=("Segoe UI", 11),
                        justify="left", anchor="w", wraplength=self._wrap())
        body.pack(anchor="w", pady=(3, 0))
        self._bubble_labels.append(body)
        if meta.get("frase") and meta.get("frase") != m["text"]:
            src = tk.Label(bubble, text=f"“{meta['frase']}”", bg=bubble_bg, fg=C["muted"],
                           font=("Segoe UI", 9, "italic"), justify="left", anchor="w", wraplength=self._wrap())
            src.pack(anchor="w", pady=(2, 0))
            self._bubble_labels.append(src)
        widgets = [row, bubble, head, body] + list(head.winfo_children())
        if not user and meta.get("source"):
            foot = tk.Frame(bubble, bg=bubble_bg)
            foot.pack(fill="x", pady=(4, 0))
            parts = [f"fonte: {meta['source']}"]
            if meta.get("refs"):
                parts.append(", ".join(dict.fromkeys(meta["refs"])))
            if "confidence" in meta:
                parts.append(f"confiança {meta['confidence']:.2f}")
            ag = meta.get("agent")
            if ag and ag.get("ferramenta") not in (None, "cerebro"):
                parts.append(f"agente: {ag['ferramenta']}")
            tk.Label(foot, text=" · ".join(parts), bg=bubble_bg, fg=C["muted"],
                     font=("Segoe UI", 8, "italic")).pack(side="left")
            widgets.append(foot)
            if index is not None and meta["source"] not in SYSTEM_SOURCES:
                vote = meta.get("vote", 0)
                for value, icon in ((-1, "👎"), (1, "👍")):
                    on = vote == value
                    b = tk.Label(foot, text=icon, bg=bubble_bg, cursor="hand2", font=("Segoe UI Emoji", 10),
                                 fg=(C["good"] if value > 0 else C["bad"]) if on else C["muted"])
                    b.pack(side="right", padx=(6, 0))
                    b.bind("<Button-1>", lambda e, i=index, v=value: self.vote(i, v))
                    widgets.append(b)
        for w in widgets:
            w.bind("<MouseWheel>", self._scroll)
            if w is not row:
                w.bind("<Button-3>", lambda e, t=m["text"], ag=meta.get("agent"): self._copy_menu(e, t, ag))
        t = self.text
        t.configure(state="normal")
        t.window_create("end", window=row, padx=4, pady=5)
        t.insert("end", "\n", "right" if user else "left")
        t.configure(state="disabled")
        self.root.after_idle(lambda: t.yview_moveto(1.0))   # depois do layout, rola até o fim
        return row

    # --------------------------------------------------------- conversa ---
    def _on_enter(self, event):
        if event.state & 0x1:      # Shift+Enter = nova linha
            return None
        self.send()
        return "break"

    def _bot_say(self, text, meta):
        msg = ChatStore.add_message(self.chat, "bot", text, meta)
        self._render(msg, index=len(self.chat["messages"]) - 1)
        self.store.save(self.chat)
        self.update_info()
        self.refresh_list()

    def send(self, msg=None):
        msg = (msg or self.entry.get("1.0", "end")).strip()
        if not msg:
            return
        if self.loading:
            self.set_status("Ainda carregando o cérebro… um segundo.")
            return
        self.entry.delete("1.0", "end")
        chat = self.chat
        history = list(chat["messages"])
        user_msg = ChatStore.add_message(chat, "user", msg)
        self._render(user_msg, index=len(chat["messages"]) - 1)
        if chat["title"] == "Novo chat" and not msg.startswith("/"):
            chat["title"] = msg[:40] + ("…" if len(msg) > 40 else "")
        self.root.update_idletasks()
        if msg.startswith("/"):
            text, meta = self.command(msg)
        else:
            if self.agent_on or extract_app_name(msg):
                agent = Agent(self.brain, DATA / "agente.log")
                agent.launch_apps = False               # o app abre o atalho uma vez, no _do_action
                r = agent.run(msg, history)             # decisor escolhe a ferramenta
            else:                                       # modo simples: só busca/diálogo (+ ortografia)
                fixed, changes = self.brain.spell(msg)
                r = self.brain.reply(fixed if changes else msg, history)
                if changes:
                    r["correcao"] = fixed
            self.brain.observe_user(msg, chat["id"])
            text = r["text"]
            meta = {k: r[k] for k in ("source", "refs", "confidence", "lang", "top", "agent", "correcao", "frase")
                    if r.get(k) is not None}
            meta["q"] = msg
            action = r.get("action")
            if action:
                self._bot_say(text, meta)
                self._do_action(action)
                return
        self._bot_say(text, meta)
        self.refresh_suggestions(meta.get("refs", []))

    def vote(self, index, value):
        """👍/👎: grava o voto, ensina o cérebro e, no 👎, tenta responder de novo."""
        msgs = self.chat["messages"]
        m = msgs[index]
        meta = m.setdefault("meta", {})
        question = meta.get("q") or next((x["text"] for x in reversed(msgs[:index]) if x["role"] == "user"), "")
        if meta.get("vote") == value:
            return
        meta["vote"] = value
        self.feedback.vote(question, m["text"], value)
        threading.Thread(target=self._retrain_reranker, daemon=True).start()   # aprende com o voto
        self.store.save(self.chat)
        self.open_chat(self.chat)
        if value < 0 and question and not self.loading:
            history = msgs[:index]
            r = self.brain.reply(question, history)
            if r["text"] != m["text"]:
                meta2 = {k: r[k] for k in ("source", "refs", "confidence", "lang", "top") if k in r}
                meta2["q"] = question
                self._bot_say("Foi mal! Tentando de novo: " + r["text"], meta2)
            else:
                self._bot_say("Foi mal! Não achei nada melhor ainda. Me ensina com /ensinar pergunta = resposta "
                              "ou me dá um texto sobre isso.", {"source": "sistema"})

    def _retrain_reranker(self):
        try:
            n = self.brain.train_reranker(self.feedback.items)
            self.root.after(0, self.set_status, f"Reranker: {n} votos" + (" (ativo)" if n >= 6 else
                                                                            " (liga com 6+)"))
        except Exception:
            pass

    def refresh_suggestions(self, refs=()):
        for w in self.sugg_bar.winfo_children():
            w.destroy()
        if self.loading or not self.brain.ready:
            return
        options = [f"Me fala mais sobre {r}" for r in dict.fromkeys(refs) if r != "memória"][:1]
        options += self.brain.suggestions(3 - len(options), avoid=refs)
        self._label(self.sugg_bar, "Sugestões:", 9, "muted").pack(side="left", padx=(2, 6))
        for s in options:
            self._btn(self.sugg_bar, s, lambda s=s: self.send(s), small=True, bg=C["chip"]).pack(side="left",
                                                                                                padx=3)
        self._btn(self.sugg_bar, "↻", lambda: self.refresh_suggestions(), small=True, bg=C["bg"]).pack(side="left")

    # --------------------------------------------------------- comandos ---
    def command(self, msg):
        cmd, _, arg = msg.partition(" ")
        arg = arg.strip()
        handlers = {"/ajuda": self.cmd_help, "/help": self.cmd_help, "/ensinar": self.cmd_teach,
                    "/similares": self.cmd_similar, "/criativo": self.cmd_creative,
                    "/memoria": self.cmd_memory, "/esquecer": self.cmd_forget, "/stats": self.cmd_stats,
                    "/decidir": self.cmd_decide, "/decisao": self.cmd_label}
        fn = handlers.get(cmd.lower())
        return fn(arg) if fn else (f"Comando desconhecido: {cmd}. Digite /ajuda.", {"source": "sistema"})

    def cmd_decide(self, arg):
        if not arg:
            return "Uso: /decidir texto", {"source": "sistema"}
        if not self.brain.decisor:
            return "O decisor ainda não foi treinado (falta corpus/decisoes/*.tsv).", {"source": "sistema"}
        lines = []
        for field in ("intencao", "reacao"):
            d = self.brain.decisor.decide(arg, field)
            alts = ", ".join(f"{k} {v:.2f}" for k, v in d["alternativas"])
            lines.append(f"{field}: {d['decisao']} (confiança {d['confianca']:.2f}) — alternativas: {alts}")
        return "\n".join(lines), {"source": "sistema"}

    def cmd_label(self, arg):
        label, sep, example = arg.partition("=")
        label, example = label.strip().lower(), example.strip()
        valid = set(self.brain.decisor.heads["intencao"].labels) if self.brain.decisor else set()
        if not sep or not example or (valid and label not in valid):
            return f"Uso: /decisao rótulo = texto  (rótulos: {', '.join(sorted(valid))})", {"source": "sistema"}
        path = CORPUS / "decisoes" / "ensinado.tsv"
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a", encoding="utf-8") as f:
            f.write(f"intencao\t{label}\t{example}\n")
        return (f"Anotado: \"{example}\" → {label}. Entra no decisor no próximo treino (Ctrl+T).",
                {"source": "sistema"})

    def cmd_help(self, _):
        return HELP, {"source": "sistema"}

    def cmd_teach(self, arg):
        q, sep, a = arg.partition("=")
        if not sep or not q.strip() or not a.strip():
            return "Uso: /ensinar pergunta = resposta", {"source": "sistema"}
        lang = self.brain.teach(q.strip(), a.strip())
        return (f"Aprendi! Salvo em corpus/{lang}/aprendido.dlg — já vale agora e entra no próximo treino.",
                {"source": "sistema"})

    def cmd_similar(self, arg):
        if not arg:
            return "Uso: /similares palavra", {"source": "sistema"}
        sims = self.brain.similar(arg)
        if not sims:
            return f"Não conheço '{arg}' o suficiente pra ter um vetor dela.", {"source": "sistema"}
        return "Parecidas com '{}': {}".format(arg, ", ".join(f"{t} ({s:.2f})" for s, t in sims)), \
            {"source": "embeddings"}

    def cmd_creative(self, arg):
        if not self.brain.ready:
            return "Treine o modelo primeiro.", {"source": "sistema"}
        return self.brain.creative(arg, unsure=False)["text"], {"source": "criativo"}

    def cmd_memory(self, _):
        items = self.memory.statements()
        if not items:
            return "Ainda não lembro de nada que você me contou.", {"source": "memoria"}
        return "O que eu lembro:\n" + "\n".join(f"• {s}" for s in items[-20:]), {"source": "memoria"}

    def cmd_forget(self, _):
        self.memory.clear()
        return "Memória apagada.", {"source": "sistema"}

    def cmd_stats(self, _):
        return self._model_summary(long=True), {"source": "sistema"}

    def _model_summary(self, long=False):
        m = self.brain.meta
        if not self.brain.ready:
            return "Modelo não treinado."
        s = (f"Modelo de {fmt_time(m['trained_at'], True)}: {m['docs']} docs, {m['sentences']} frases, "
             f"{m['prompts']} perguntas de diálogo, {m['vocab']} termos, {m['embeddings']} embeddings.")
        if long:
            s += (f"\nTrigramas: {m['trigram_contexts']} contextos · memórias usadas no treino: {m['memories']}"
                  f" · idiomas: {m['langs']} · treino levou {m['seconds']}s"
                  f"\nArquivos: {len(m['files'])} em corpus/ · memórias atuais: {len(self.memory.items)}"
                  f" · votos 👍/👎: {len(self.feedback)}")
        return s

    # ------------------------------------------------------ treinamento ---
    def set_status(self, text):
        self.status.configure(text=text)

    def write_log(self, line):
        self.log.configure(state="normal")
        self.log.insert("end", time.strftime("[%H:%M:%S] ") + line + "\n")
        self.log.see("end")
        self.log.configure(state="disabled")

    def update_stats(self, before):
        m = self.brain.meta if self.brain.ready else {}
        for key, (val, delta) in self.stat_labels.items():
            now = stat_value(m, key)
            val.configure(text=f"{now:,}".replace(",", "."))
            d = now - stat_value(before, key) if before else 0
            delta.configure(text=(f"+{d:,}" if d > 0 else (f"{d:,}" if d < 0 else "")).replace(",", "."),
                            fg=C["good"] if d >= 0 else C["bad"])
        if m:
            langs = ", ".join(f"{k}: {v}" for k, v in m.get("langs", {}).items())
            self.trained_lbl.configure(text=f"Último treino: {fmt_time(m['trained_at'], True)} "
                                            f"({m['seconds']}s) · documentos por idioma: {langs}")

    def refresh_imported(self):
        self.tree.delete(*self.tree.get_children())
        for p in importer.list_imported(CORPUS):
            try:
                info = importer.describe(p, light=True)     # com cache: arquivo grande não trava
            except Exception:
                continue
            lang = p.relative_to(CORPUS).parts[0]
            kind = "wikipedia" if p.parent.name == "wiki" else info["kind"]
            self.tree.insert("", "end", iid=str(p), values=(p.name, lang, kind, info["sentences"],
                                                            fmt_time(p.stat().st_mtime, True)))

    def _on_tree_select(self, _):
        sel = self.tree.selection()
        if sel and self.brain.ready:
            info = importer.describe(sel[0])
            info["lang"] = self.brain.lid.predict(info["text"][:3000])[0]
            self.show_comment([info], set(self.brain.idf))

    def remove_selected(self):
        sel = self.tree.selection()
        if not sel:
            return
        names = "\n".join(os.path.basename(s) for s in sel)
        if not messagebox.askyesno("Remover", f"Remover do corpus (o arquivo é apagado):\n{names}\n\n"
                                              "Depois eu retreino pra esquecer.", parent=self.root):
            return
        for s in sel:
            importer.remove_imported(s, CORPUS)
            self.write_log(f"removido: {os.path.basename(s)}")
        self.refresh_imported()
        self.train()

    def pick_files(self):
        files = filedialog.askopenfilenames(
            parent=self.root, title="Arquivos para o ConsAlex aprender",
            filetypes=[("Textos", "*.txt *.html *.htm *.md *.dlg *.xhtml *.markdown"), ("Todos", "*.*")])
        if files:
            self.on_drop(list(files))

    def on_drop(self, files):
        """Arquivo solto/escolhido. No Chat: ele lê, treina e comenta no chat. No Treinamento: no painel.
        Importar, treinar e resumir rodam fora da interface (arquivo de 15 MB não trava a janela)."""
        self.hide_drop_overlay()
        files = [f for f in files if f]
        if not files:
            return
        in_chat = self.tabs.select() == str(self.chat_tab)
        auto = self.auto_train.get() or in_chat
        names = ", ".join(os.path.basename(f) for f in files)
        mb = sum(os.path.getsize(f) for f in files if os.path.isfile(f)) / 1e6
        if in_chat:
            size = f"{mb:.1f} MB" if mb >= 1 else (f"{mb * 1000:.0f} KB" if mb >= 0.001 else "<1 KB")
            self._bot_say(f"Recebi {names} ({size}). Lendo e treinando… já te conto o que entendi."
                          + (" Arquivo grande, pode levar uns minutos." if mb > 3 else ""),
                          {"source": "treinamento"})
        else:
            self.tabs.select(self.train_tab)
        lid = self.brain.lid if self.brain.ready else None

        def job(log):
            infos, skipped = [], []
            for f in files:
                try:
                    log(f"importando {os.path.basename(f)}…")
                    info = importer.import_file(f, CORPUS, lid)
                    infos.append(info)
                    log(f"importado: {os.path.basename(f)} → {info['dest'].relative_to(ROOT)} "
                        f"({info['lang']}, {info['kind']}, {info['docs']} seções, {info['sentences']} frases)")
                except Exception as e:
                    skipped.append(f"{os.path.basename(f)} ({e})")
                    log(f"ignorado: {os.path.basename(f)} — {e}")
            if infos and auto:
                train_in_subprocess(log)
            return {"infos": infos, "skipped": skipped, "trained": bool(infos and auto)}

        def prepare(result, brain, old_vocab):          # roda na thread, já com o cérebro novo
            result["comments"] = [summary.comment(i, old_vocab, brain) for i in result["infos"]]
            for i in result["infos"]:
                i.pop("text", None)                     # não segura 15 MB na memória da UI
            return result

        def after(result, _old):
            self.refresh_imported()
            if result["skipped"]:
                msg = "Não consegui ler: " + "; ".join(result["skipped"])
                if in_chat:
                    self._bot_say(msg, {"source": "sistema"})
                else:
                    self.write_log(msg)
            if result["infos"] and not result["trained"]:
                self.write_log("Arquivos prontos. Clique em 'Treinar agora' quando quiser.")
            if result.get("comments"):
                self._show_comments(result["comments"], [i["title"] for i in result["infos"]], in_chat)

        self._run_bg(job, after, label=f"Importando {names}", prepare=prepare,
                     reload=lambda r: r["trained"])

    def _run_bg(self, job, after=None, label="Treinando…", prepare=None, reload=None):
        """Roda um treino numa thread; se já tem um rodando, entra na fila."""
        if self.training:
            self.jobs.append((job, after, label, prepare, reload))
            self.write_log(f"Na fila: {label}")
            return
        self.training = True
        before = dict(self.brain.meta) if self.brain.ready else {}
        old_vocab = set(self.brain.idf) if self.brain.ready else set()
        self.progress.start(12)
        self.side_progress.grid()
        self.side_progress.start(12)
        self.write_log(label)

        def log(m):
            self.root.after(0, self.write_log, m)
            self.root.after(0, self.set_status, m)

        def work():
            err, result, brain = None, None, None
            try:
                result = job(log)
                if reload is None or reload(result):
                    log("Carregando o modelo novo…")
                    brain = ConsAlex(MODEL, self.memory, CORPUS, feedback=self.feedback)   # fora da UI
                if prepare:
                    result = prepare(result, brain or self.brain, old_vocab)
            except Exception as e:   # mostra o erro na UI em vez de morrer calado
                err = e
            self.root.after(0, finish, err, result, brain)

        def finish(err, result, brain):
            self.training = False
            self.progress.stop()
            self.side_progress.stop()
            self.side_progress.grid_remove()
            if err:
                self.write_log(f"ERRO: {err}")
                self.set_status(f"Erro: {err}")
                messagebox.showerror("ConsAlex", str(err), parent=self.root)
            else:
                if brain is not None:
                    self.brain, self.loading = brain, False
                    import gc
                    gc.collect()                        # devolve logo a memória do modelo antigo
                self.update_stats(before)
                self.refresh_imported()
                self.set_status(self._model_summary())
                if after:
                    after(result, old_vocab)
            if self.jobs:
                self._run_bg(*self.jobs.pop(0))

        threading.Thread(target=work, daemon=True).start()

    def train(self, infos=None, to_chat=False):
        def after(_r, old):
            if infos:
                self.show_comment(infos, old, to_chat=to_chat)
            else:
                self.refresh_suggestions()
        self._run_bg(train_in_subprocess, after)

    # ------------------------------------------------------------ agente ---
    def _paint_agent_btn(self):
        if self.agent_on:
            self.agent_btn.configure(text="⚡ Agente\nligado", bg=AgentCursor.YELLOW, fg="#111",
                                     activebackground="#ffe066")
        else:
            self.agent_btn.configure(text="Agente\ndesligado", bg=C["panel"], fg=C["muted"],
                                     activebackground=C["sel"])

    def toggle_agent(self):
        self.agent_on = not self.agent_on
        self.config["agente"] = self.agent_on
        save_json(DATA / "config.json", self.config)
        self._paint_agent_btn()
        self.set_status("Agente ligado: ferramentas e ações (com confirmação)." if self.agent_on else
                        "Agente desligado: só busca e diálogo, sem ferramentas nem ações.")

    def _agent_log(self, **entry):
        Agent(self.brain, DATA / "agente.log").log(entry)

    def _tab_point(self, index):
        """Onde fica a aba `index` do notebook (pra o cursor mirar)."""
        self.root.update_idletasks()
        xs = []
        for x in range(0, self.tabs.winfo_width(), 6):
            try:
                if self.tabs.index(f"@{x},12") == index:
                    xs.append(x)
            except tk.TclError:
                continue
        w = max(1, self.tabs.winfo_width())
        return ((min(xs) + max(xs)) / 2 / w if xs else 0.2), 12 / max(1, self.tabs.winfo_height())

    def _allowed(self, action, question):
        """Permissão do agente: pré-autorizada em data/config.json ("permissoes") ou pergunta na hora.
        Mesmo pré-autorizado, continua tudo no log e restrito à Wikipedia / às suas pastas."""
        if (self.config.get("permissoes") or {}).get(action):
            return True
        return messagebox.askyesno("Agente", question, parent=self.root)

    def _do_action(self, action):
        """Ações que o agente pede. Tudo que baixa, abre ou treina pede confirmação e vai pro log."""
        kind = action["type"]
        if kind == "vote":
            self.vote(action["index"], action["value"])
            self._agent_log(acao="voto", valor=action["value"], permitido=True)
        elif kind == "wiki":
            title, lang = action["title"], action.get("lang", "pt")
            dx, dy = self._tab_point(1)

            def at_tab():
                self.cursor.click(None, lambda: (self.tabs.select(self.train_tab),
                                                 self.cursor.move_to(self.wiki_btn, at_button)))

            def at_button():
                self.cursor.click(self.wiki_btn, ask)

            def ask():
                ok = self._allowed("wiki", f"O agente quer baixar “{title}” ({lang}) da Wikipedia "
                                           "e treinar com ele.\n\nPermitir?")
                self.cursor.hide(200)
                self.tabs.select(self.chat_tab)
                self._agent_log(acao="wiki", titulo=title, idioma=lang, permitido=ok)
                if ok:
                    self.wiki_learn(title, lang, in_chat=True)
                else:
                    self._bot_say("Beleza, não baixei nada.", {"source": "sistema"})
            self.cursor.move_to(self.tabs, at_tab, dx=dx, dy=dy)
        elif kind in ("open_file", "pick_file"):
            def at_button():
                self.cursor.click(self.attach_btn, choose)

            def choose():
                path = action.get("path")
                if not path:
                    path = filedialog.askopenfilename(
                        parent=self.root, title="O agente vai ler este arquivo",
                        filetypes=[("Textos", "*.txt *.html *.htm *.md *.dlg *.xhtml *.markdown")])
                self.cursor.hide(200)
                if not path:
                    self._agent_log(acao="abrir_arquivo", arquivo=None, permitido=False)
                    self._bot_say("Ok, nenhum arquivo escolhido.", {"source": "sistema"})
                    return
                self._agent_log(acao="abrir_arquivo", arquivo=str(path), permitido=True)
                self._agent_read_file(path)
            self.cursor.move_to(self.attach_btn, at_button)
        elif kind == "open_app":
            path = action.get("path")
            name = action.get("name") or (os.path.splitext(os.path.basename(path))[0] if path else "")
            ok = False
            err = None
            if path and os.path.isfile(path):
                try:
                    os.startfile(path)
                    ok = True
                except OSError as e:
                    err = e
            self._agent_log(acao="abrir_app", aplicativo=name, arquivo=str(path or ""), permitido=ok,
                            erro=None if ok else str(err or "atalho não encontrado"))

    def _agent_read_file(self, path):
        """Lê (sem copiar nada pro corpus), comenta no chat e pergunta se é pra aprender."""
        name = os.path.basename(path)
        self._bot_say(f"Lendo {name}…", {"source": "agente"})

        def work():
            try:
                title, text, ext = importer.convert(path)
                docs = [] if ext == ".dlg" else __import__("consalex.corpus", fromlist=["x"]).parse_knowledge(text, title)
                info = {"title": title, "text": text, "kind": "diálogo" if ext == ".dlg" else "conhecimento",
                        "lang": self.brain.lid.predict(text[:4000])[0],
                        "sentences": sum(len(p) for d in docs for p in d["paragraphs"]) or 1}
                c = summary.comment(info, set(self.brain.idf), self.brain)
                self.root.after(0, done, c["text"], None)
            except Exception as e:
                self.root.after(0, done, None, e)

        def done(comment, err):
            if err:
                self._bot_say(f"Não consegui ler {name}: {err}", {"source": "sistema"})
                return
            self._bot_say(comment, {"source": "agente", "refs": [name]})
            ok = self._allowed("aprender_arquivo", f"Quer que eu APRENDA “{name}”?\n\n"
                                                   "(copia pro corpus/importados e treina)")
            self._agent_log(acao="aprender_arquivo", arquivo=str(path), permitido=ok)
            if ok:
                self.on_drop([path])
        threading.Thread(target=work, daemon=True).start()

    def wiki_dialog(self):
        title = simpledialog.askstring("Wikipedia", "Título do artigo (ex.: Santos Dumont):", parent=self.root)
        if not title or not title.strip():
            return
        lang = simpledialog.askstring("Wikipedia", "Idioma (pt, en, ...):", initialvalue="pt",
                                      parent=self.root)
        if not lang:
            return
        self.wiki_learn(title.strip(), lang.strip().lower(), self.tabs.select() == str(self.chat_tab))

    def wiki_learn(self, title, lang, in_chat=False):
        def failed(msg):
            if in_chat:
                self._bot_say(msg, {"source": "sistema"})

        def job(log):
            log(f"Baixando '{title}' ({lang}) da Wikipedia…")
            try:
                path, real = wiki.download(title.strip(), lang, CORPUS)
            except Exception as e:
                self.root.after(0, failed, f"Não consegui baixar '{title}' da Wikipedia: {e}")
                raise
            log(f"Salvo {path.name}. Treinando…")
            train_in_subprocess(log)
            info = importer.describe(path)
            info.update(title=real, lang=lang)
            return info

        self._run_bg(job, lambda info, old: self.show_comment([info], old, to_chat=in_chat),
                     label=f"Wikipedia: {title}")

    # ------------------------------------------------------- comentário ---
    def show_comment(self, infos, old_vocab, to_chat=False):
        comments = [summary.comment(info, old_vocab, self.brain) for info in infos or []]
        self._show_comments(comments, [i["title"] for i in infos or []], to_chat)

    def _show_comments(self, comments, titles, to_chat=False):
        parts = [c["text"] for c in comments]
        kws = [k for c in comments for k in c["keywords"]]
        if not parts:
            return
        self.last_keywords = kws
        self.last_comment = "\n\n".join(parts)
        self._set_text(self.comment_box, self.last_comment)
        if to_chat:
            self.tabs.select(self.chat_tab)
            self._bot_say(self.last_comment, {"source": "treinamento", "refs": titles})
            self.refresh_suggestions(titles)

    def another_sentence(self):
        if not self.brain.ready:
            return
        seeds = summary._surface_for(self.last_comment, self.last_keywords) if self.last_keywords else []
        seeds = [s for s in seeds if s in self.brain.ng.bi] or [None]
        g = self.brain.ng.generate(seed=self.brain.rng.choice(seeds), rng=self.brain.rng)
        self.last_comment = (self.last_comment + "\n\n" if self.last_comment else "") + "Outra: " + g
        self._set_text(self.comment_box, self.last_comment)
        self.comment_box.see("end")

    def comment_to_chat(self):
        if not self.last_comment:
            return
        self.tabs.select(self.chat_tab)
        self._bot_say(self.last_comment, {"source": "treinamento"})


def main():
    if "--treinar" in sys.argv:
        train_headless()
        return
    if os.name == "nt":
        try:   # janela nítida em telas com escala (125%, 150%...)
            import ctypes
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except Exception:
            pass
    root, mode = make_root()
    App(root, mode)
    root.mainloop()


if __name__ == "__main__":
    main()
