"""PDF fonts for the Japanese labels in the R7 figures."""
import matplotlib
from matplotlib import font_manager as fm
from matplotlib.backends.backend_pdf import RendererPdf

def setup_japanese():
    """Outline Japanese labels for PDF portability. Keep tick numerals unchanged."""
    for name in ("Hiragino Sans", "Noto Sans CJK JP", "Noto Sans JP", "Yu Gothic",
                 "YuGothic", "IPAexGothic", "IPAGothic", "Meiryo"):
        try:
            fm.findfont(name, fallback_to_default=False)
        except ValueError:
            continue
        matplotlib.rcParams["font.family"] = ["DejaVu Sans", name]
        break
    else:
        raise ValueError("Please install a Japanese typeface such as Noto Sans CJK JP.")
    original = RendererPdf.draw_text

    def draw_text(self, gc, x, y, s, prop, angle, ismath=False, mtext=None):
        if any(ord(c) >= 0x3000 for c in s):
            return self._draw_text_as_path(gc, x, y, s, prop, angle, ismath, mtext)
        return original(self, gc, x, y, s, prop, angle, ismath, mtext)

    RendererPdf.draw_text = draw_text
