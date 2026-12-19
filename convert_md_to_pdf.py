"""
Markdown to Academic PDF Converter
Converts Markdown files into publication-ready PDFs using Microsoft Edge headless engine.
"""

import os
import re
import subprocess
import markdown

def latex_to_unicode(text):
    """Converts inline LaTeX math to clean HTML/Unicode typography for offline printing."""
    replacements = [
        (r'\$p\s*\\ge\s*0\.05\$', '<i>p</i> &ge; 0.05'),
        (r'\$p\s*<\s*0\.001\$', '<i>p</i> &lt; 0.001'),
        (r'\$r\s*=\s*\+0\.221\$', '<i>r</i> = +0.221'),
        (r'\$r\s*=\s*\+0\.22\$', '<i>r</i> = +0.22'),
        (r'\$r\s*=\s*-0\.006\$', '<i>r</i> = -0.006'),
        (r'\$\\mu\s*=\s*72\.3,\s*\\sigma\s*=\s*15\.6\$', '&mu; = 72.3, &sigma; = 15.6'),
        (r'\$n\s*=\s*25,843\$', '<i>n</i> = 25,843'),
        (r'\$R\^2\s*\\approx\s*0\$', '<i>R</i><sup>2</sup> &asymp; 0'),
        (r'\\le', '&le;'),
        (r'\\ge', '&ge;'),
        (r'\\mu', '&mu;'),
        (r'\\sigma', '&sigma;'),
        (r'\\approx', '&asymp;'),
        (r'\\times', '&times;'),
    ]
    for pattern, repl in replacements:
        text = re.sub(pattern, repl, text)

    def math_cleaner(match):
        content = match.group(1)
        content = content.replace(r'\ge', '&ge;').replace(r'\le', '&le;')
        content = content.replace(r'\mu', '&mu;').replace(r'\sigma', '&sigma;')
        content = content.replace(r'\times', '&times;').replace(r'\approx', '&asymp;')
        return f'<span class="math"><i>{content}</i></span>'

    text = re.sub(r'\$(.*?)\$', math_cleaner, text)
    return text

def convert_md_to_pdf(md_filename, pdf_filename):
    root_dir = os.path.dirname(os.path.abspath(__file__))
    md_path = os.path.join(root_dir, md_filename)
    pdf_path = os.path.join(root_dir, pdf_filename)
    html_path = os.path.join(root_dir, f'_temp_{os.path.splitext(md_filename)[0]}.html')

    print(f"Reading markdown: {md_path}")
    with open(md_path, 'r', encoding='utf-8') as f:
        md_text = f.read()

    # Pre-process LaTeX symbols
    md_text = latex_to_unicode(md_text)

    # Convert to HTML with extensions
    html_body = markdown.markdown(
        md_text,
        extensions=['extra', 'tables', 'fenced_code', 'nl2br', 'sane_lists']
    )

    full_html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>{os.path.splitext(md_filename)[0]}</title>
<style>
    @page {{
        size: A4 portrait;
        margin: 18mm 16mm 18mm 16mm;
    }}

    body {{
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
        font-size: 10.5pt;
        line-height: 1.55;
        color: #2d3748;
        background-color: #ffffff;
        margin: 0;
        padding: 0;
    }}

    h1 {{
        font-size: 18pt;
        color: #1a365d;
        border-bottom: 2px solid #2b6cb0;
        padding-bottom: 6px;
        margin-top: 0;
        margin-bottom: 12px;
        break-after: avoid;
    }}

    h2 {{
        font-size: 13.5pt;
        color: #2b6cb0;
        border-bottom: 1px solid #e2e8f0;
        padding-bottom: 4px;
        margin-top: 18px;
        margin-bottom: 10px;
        break-after: avoid;
    }}

    h3 {{
        font-size: 11.5pt;
        color: #2d3748;
        margin-top: 14px;
        margin-bottom: 6px;
        break-after: avoid;
    }}

    p {{
        margin-top: 0;
        margin-bottom: 8px;
    }}

    hr {{
        border: 0;
        height: 1px;
        background: #e2e8f0;
        margin: 16px 0;
    }}

    /* Tables */
    table {{
        width: 100%;
        border-collapse: collapse;
        margin: 14px 0;
        font-size: 9.5pt;
        break-inside: avoid;
    }}

    th {{
        background-color: #2b6cb0;
        color: #ffffff;
        text-align: left;
        padding: 7px 10px;
        font-weight: 600;
        border: 1px solid #2b6cb0;
    }}

    td {{
        padding: 6px 10px;
        border: 1px solid #e2e8f0;
    }}

    tr:nth-child(even) {{
        background-color: #f7fafc;
    }}

    /* Code Blocks & Scripts */
    pre {{
        background-color: #f7fafc;
        border: 1px solid #e2e8f0;
        border-radius: 5px;
        padding: 10px 14px;
        font-family: Consolas, "Liberation Mono", Courier, monospace;
        font-size: 9pt;
        line-height: 1.45;
        overflow-x: auto;
        break-inside: avoid;
        margin: 12px 0;
    }}

    code {{
        background-color: #edf2f7;
        padding: 1px 4px;
        border-radius: 3px;
        font-family: Consolas, monospace;
        font-size: 9.5pt;
        color: #805ad5;
    }}

    pre code {{
        background-color: transparent;
        padding: 0;
        color: #2d3748;
    }}

    /* Blockquotes (Speaker Scripts / Notes) */
    blockquote {{
        margin: 10px 0;
        padding: 8px 14px;
        background-color: #ebf8ff;
        border-left: 4px solid #3182ce;
        color: #2c5282;
        font-style: normal;
        border-radius: 0 4px 4px 0;
        break-inside: avoid;
    }}

    /* Images */
    img {{
        max-width: 100%;
        height: auto;
        display: block;
        margin: 14px auto;
        border-radius: 4px;
        box-shadow: 0 1px 3px rgba(0,0,0,0.1);
        break-inside: avoid;
    }}

    ul, ol {{
        margin-top: 0;
        margin-bottom: 8px;
        padding-left: 20px;
    }}

    li {{
        margin-bottom: 3px;
    }}

    strong {{
        color: #1a202c;
    }}

    .math {{
        font-family: "Cambria Math", "Times New Roman", serif;
    }}
</style>
</head>
<body>
{html_body}
</body>
</html>
"""

    with open(html_path, 'w', encoding='utf-8') as f:
        f.write(full_html)

    edge_paths = [
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Google\Chrome\Application\chrome.exe"
    ]
    browser_exe = None
    for p in edge_paths:
        if os.path.exists(p):
            browser_exe = p
            break

    if not browser_exe:
        raise RuntimeError("No headless browser found.")

    cmd = [
        browser_exe,
        "--headless",
        "--disable-gpu",
        "--run-all-compositor-stages-before-draw",
        f"--print-to-pdf={pdf_path}",
        html_path
    ]

    subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    if os.path.exists(html_path):
        os.remove(html_path)

    if os.path.exists(pdf_path):
        print(f"SUCCESS: Created {pdf_filename} ({os.path.getsize(pdf_path):,} bytes)")
        return True
    return False

if __name__ == '__main__':
    convert_md_to_pdf('DSA_101_Project_Checkpoint.md', 'DSA_101_Project_Checkpoint.pdf')
