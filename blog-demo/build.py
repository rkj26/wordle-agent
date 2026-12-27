"""Build one portable HTML file without runtime dependencies."""
from pathlib import Path

root = Path(__file__).resolve().parent
html = (root / "index.html").read_text()
html = html.replace('<link rel="stylesheet" href="style.css">', '<style>' + (root / "style.css").read_text() + '</style>')
for name in ("model.js", "engine.js", "app.js"):
    content = (root / name).read_text().replace('</script', '<\\/script')
    html = html.replace(f'<script src="{name}"></script>', '<script>' + content + '</script>')
(root / "wordle-game.html").write_text(html)
print(f"Built wordle-game.html ({len(html.encode()) / 1024:.0f} KB)")
