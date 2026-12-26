"""Arrastar e soltar arquivos do Explorer na janela ("pega e joga").

Dois caminhos:
  1. tkdnd (pacote `tkinterdnd2`): usa o drag-and-drop OLE do Windows — o mesmo que o
     Explorer usa — e ainda avisa quando o arquivo entra/sai de cima da janela (dá pra
     mostrar "solte aqui"). É o que vai dentro do .exe.
  2. WinAPI pura (fallback, sem instalar nada): DragAcceptFiles + WM_DROPFILES via ctypes.
     O callback do Windows NÃO pode chamar o Tk (roda dentro do loop de eventos dele);
     ele só enfileira os caminhos e um `after` do Tk busca a fila.

Uso:
    root, mode = make_root()
    enable_drop(root, on_files, on_enter, on_leave, widgets=[...])
"""
import sys
import tkinter as tk

WM_DROPFILES = 0x0233
GWLP_WNDPROC = -4

_keep = []   # mantém os callbacks ctypes vivos
_queue = []  # caminhos soltos esperando o Tk buscar


def make_root():
    """Cria a janela principal, com suporte a tkdnd se o pacote existir."""
    try:
        from tkinterdnd2 import TkinterDnD
        return TkinterDnD.Tk(), "tkdnd"
    except Exception:
        return tk.Tk(), "winapi" if sys.platform == "win32" else None


def enable_drop(root, on_files, on_enter=None, on_leave=None, widgets=()):
    """Retorna o modo ativo ("tkdnd", "winapi") ou None."""
    if _enable_tkdnd(root, on_files, on_enter, on_leave, widgets):
        return "tkdnd"
    if _enable_winapi(root, on_files):
        return "winapi"
    return None


def _enable_tkdnd(root, on_files, on_enter, on_leave, widgets):
    try:
        from tkinterdnd2 import COPY, DND_FILES
    except Exception:
        return False
    if not hasattr(root, "drop_target_register"):
        return False

    def drop(event):
        files = list(root.tk.splitlist(event.data))
        if on_leave:
            on_leave()
        root.after(10, on_files, files)
        return COPY

    def enter(event):
        if on_enter:
            on_enter()
        return COPY

    def leave(event):
        if on_leave:
            on_leave()

    ok = False
    for w in (root, *widgets):
        try:
            w.drop_target_register(DND_FILES)
            w.dnd_bind("<<Drop>>", drop)
            w.dnd_bind("<<DropEnter>>", enter)
            w.dnd_bind("<<DropPosition>>", lambda e: COPY)
            w.dnd_bind("<<DropLeave>>", leave)
            ok = True
        except Exception:
            continue
    return ok


def _enable_winapi(widget, on_files):
    if sys.platform != "win32":
        return False
    try:
        import ctypes
        from ctypes import wintypes as wt

        user32, shell32 = ctypes.windll.user32, ctypes.windll.shell32
        LRESULT = ctypes.c_ssize_t
        WNDPROC = ctypes.WINFUNCTYPE(LRESULT, wt.HWND, wt.UINT, wt.WPARAM, wt.LPARAM)
        user32.GetParent.argtypes = [wt.HWND]
        user32.GetParent.restype = wt.HWND
        user32.SetWindowLongPtrW.argtypes = [wt.HWND, ctypes.c_int, ctypes.c_void_p]
        user32.SetWindowLongPtrW.restype = ctypes.c_void_p
        user32.CallWindowProcW.argtypes = [ctypes.c_void_p, wt.HWND, wt.UINT, wt.WPARAM, wt.LPARAM]
        user32.CallWindowProcW.restype = LRESULT
        shell32.DragAcceptFiles.argtypes = [wt.HWND, wt.BOOL]
        shell32.DragQueryFileW.argtypes = [ctypes.c_void_p, wt.UINT, ctypes.c_wchar_p, wt.UINT]
        shell32.DragQueryFileW.restype = wt.UINT
        shell32.DragFinish.argtypes = [ctypes.c_void_p]

        widget.update_idletasks()
        hwnd = user32.GetParent(widget.winfo_id()) if widget.winfo_toplevel() == widget else widget.winfo_id()
        old = None

        def proc(h, msg, wp, lp):
            if msg == WM_DROPFILES:
                n = shell32.DragQueryFileW(wp, 0xFFFFFFFF, None, 0)
                files = []
                for i in range(n):
                    size = shell32.DragQueryFileW(wp, i, None, 0) + 1
                    buf = ctypes.create_unicode_buffer(size)
                    shell32.DragQueryFileW(wp, i, buf, size)
                    files.append(buf.value)
                shell32.DragFinish(wp)
                _queue.append(files)
                return 0
            return user32.CallWindowProcW(old, h, msg, wp, lp)

        cb = WNDPROC(proc)
        _keep.append(cb)
        old = user32.SetWindowLongPtrW(hwnd, GWLP_WNDPROC, ctypes.cast(cb, ctypes.c_void_p))
        shell32.DragAcceptFiles(hwnd, True)

        def poll():
            while _queue:
                on_files(_queue.pop(0))
            widget.after(150, poll)

        widget.after(150, poll)
        return bool(old)
    except Exception:
        return False
