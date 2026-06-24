"""System Architecture page.

Renders ``docs/system-architecture.md`` as styled HTML inside the
Streamlit app, with custom typography, callouts, and a sticky
table-of-contents sidebar.

Multi-page routing: this file is auto-detected by Streamlit at
``app/pages/1_System_Architecture.py`` and becomes the
``/system-architecture`` route.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import streamlit as st

# make src/ importable in case we want to surface live metrics
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
	sys.path.insert(0, str(ROOT))

DOC_PATH = ROOT / "docs" / "system-architecture.md"

# --------------------------------------------------------------------------- #
# page config
# --------------------------------------------------------------------------- #
st.set_page_config(
	page_title="System Architecture — Will It Be Late?",
	page_icon="\U0001F4D6",
	layout="wide",
)

# --------------------------------------------------------------------------- #
# styling
# --------------------------------------------------------------------------- #
_CSS = """
<style>
	/* container */
	.sa-wrap { max-width: 920px; margin: 0 auto; }

	/* typography */
	.sa-wrap h1 { font-size: 2.4rem; line-height: 1.2; margin: 1.2rem 0 0.6rem;
	 border-bottom: 3px solid #4C72B0; padding-bottom: 0.4rem; }
	.sa-wrap h2 { font-size: 1.6rem; margin: 2.2rem 0 0.6rem; color: #2A3F5F;
	 border-bottom: 1px solid #e0e0e0; padding-bottom: 0.3rem; }
	.sa-wrap h3 { font-size: 1.2rem; margin: 1.4rem 0 0.4rem; color: #2A3F5F; }
	.sa-wrap p, .sa-wrap li { font-size: 1.02rem; line-height: 1.65; }
	.sa-wrap code { background: #f4f6f8; padding: 0.12em 0.36em;
	 border-radius: 4px; font-size: 0.92em; color: #c0392b; }
	.sa-wrap pre { background: #1e1e1e; color: #f8f8f2; padding: 1rem 1.2rem;
	 border-radius: 8px; overflow-x: auto; font-size: 0.88rem; line-height: 1.5; }
	.sa-wrap pre code { background: transparent; color: inherit; padding: 0; }
	.sa-wrap table { width: 100%; border-collapse: collapse; margin: 1rem 0;
	 font-size: 0.95rem; }
	.sa-wrap th, .sa-wrap td { padding: 0.55rem 0.8rem; border: 1px solid #d0d7de;
	 text-align: left; }
	.sa-wrap th { background: #f4f6f8; font-weight: 600; }
	.sa-wrap tr:nth-child(even) td { background: #fafbfc; }
	.sa-wrap a { color: #4C72B0; text-decoration: none; }
	.sa-wrap a:hover { text-decoration: underline; }
	.sa-wrap strong { color: #1f2937; }
	.sa-wrap hr { border: none; border-top: 1px solid #e0e0e0; margin: 2rem 0; }

	/* callout boxes */
	.sa-note { background: #eef5ff; border-left: 4px solid #4C72B0;
	 padding: 0.9rem 1.1rem; border-radius: 4px; margin: 1rem 0; }
	.sa-warn { background: #fff7e6; border-left: 4px solid #d68910;
	 padding: 0.9rem 1.1rem; border-radius: 4px; margin: 1rem 0; }
	.sa-tip { background: #e8f5e9; border-left: 4px solid #2e7d32;
	 padding: 0.9rem 1.1rem; border-radius: 4px; margin: 1rem 0; }

	/* table of contents */
	.sa-toc { background: #f8f9fa; border: 1px solid #e0e0e0; border-radius: 8px;
	 padding: 1rem 1.2rem; font-size: 0.9rem; }
	.sa-toc ul { list-style: none; padding-left: 0; margin: 0; }
	.sa-toc li { padding: 0.18rem 0; }
	.sa-toc a { color: #2A3F5F; }
	.sa-toc a:hover { color: #4C72B0; }
	.sa-toc .lvl2 { padding-left: 1.1rem; font-size: 0.85rem; color: #555; }

	/* hero */
	.sa-hero { background: linear-gradient(135deg, #2A3F5F 0%, #4C72B0 100%);
	 color: white; padding: 2rem 2.2rem; border-radius: 12px; margin-bottom: 2rem; }
	.sa-hero h1 { color: white; border: none; margin: 0 0 0.4rem; }
	.sa-hero p { color: #e0e8f0; margin: 0; font-size: 1.05rem; }
</style>
"""

st.markdown(_CSS, unsafe_allow_html=True)


# --------------------------------------------------------------------------- #
# markdown -> html
# --------------------------------------------------------------------------- #
def md_to_html(md: str) -> str:
	"""Minimal markdown -> HTML conversion tailored to this doc.

	Supports: headings (h1-h3), paragraphs, fenced code blocks, inline code,
	tables (pipe syntax), horizontal rules, bold, italic, links, unordered
	lists, and blockquotes (rendered as the .sa-note callout).
	"""
	lines = md.splitlines()
	out: list[str] = []
	i = 0
	in_code = False
	code_lang = ""
	code_buf: list[str] = []
	in_table = False
	table_buf: list[str] = []
	in_list = False
	in_para = False

	def close_para():
		nonlocal in_para
		if in_para:
			out.append("</p>")
			in_para = False

	def close_list():
		nonlocal in_list
		if in_list:
			out.append("</ul>")
			in_list = False

	def flush_table():
		nonlocal in_table, table_buf
		if in_table and table_buf:
			# parse pipe table: first row is header, second is separator
			rows = [r.strip() for r in table_buf if r.strip()]
			if len(rows) >= 2:
				headers = [c.strip() for c in rows[0].strip("|").split("|")]
				body = rows[2:]
				out.append("<table>")
				out.append("<thead><tr>" + "".join(f"<th>{inline(h)}</th>" for h in headers) + "</tr></thead>")
				out.append("<tbody>")
				for r in body:
					cells = [c.strip() for c in r.strip("|").split("|")]
					out.append("<tr>" + "".join(f"<td>{inline(c)}</td>" for c in cells) + "</tr>")
				out.append("</tbody></table>")
		in_table = False
		table_buf = []

	def inline(s: str) -> str:
		# escape html
		s = s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
		# inline code
		s = re.sub(r"`([^`]+)`", r"<code>\1</code>", s)
		# links [text](url)
		s = re.sub(r"\[([^\]]+)\]\(([^\)]+)\)", r'<a href="\2">\1</a>', s)
		# bold **text**
		s = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", s)
		# italic *text*
		s = re.sub(r"(?<!\*)\*([^*]+)\*(?!\*)", r"<em>\1</em>", s)
		return s

	while i < len(lines):
		line = lines[i]
		stripped = line.strip()

		# fenced code
		if stripped.startswith("```"):
			if not in_code:
				close_para(); close_list(); flush_table()
				in_code = True
				code_lang = stripped[3:].strip()
				code_buf = []
			else:
				lang_class = f' class="language-{code_lang}"' if code_lang else ""
				out.append(f"<pre><code{lang_class}>" + "\n".join(code_buf) + "</code></pre>")
				in_code = False
			i += 1
			continue
		if in_code:
			code_buf.append(line)
			i += 1
			continue

		# table detection (line that starts and ends with |)
		is_table_line = stripped.startswith("|") and stripped.endswith("|")
		# separator row like |---|---|
		is_sep = is_table_line and re.match(r"^\|[\s\-:|]+\|$", stripped) is not None
		if is_table_line and not in_table:
			close_para(); close_list()
			in_table = True
			table_buf = [line]
			i += 1
			continue
		if in_table and is_table_line:
			table_buf.append(line)
			i += 1
			continue
		if in_table and not is_table_line:
			flush_table()

		# horizontal rule
		if re.match(r"^-{3,}$", stripped):
			close_para(); close_list()
			out.append("<hr>")
			i += 1
			continue

		# headings
		m = re.match(r"^(#{1,3})\s+(.*)$", stripped)
		if m:
			close_para(); close_list()
			level = len(m.group(1))
			out.append(f"<h{level}>{inline(m.group(2))}</h{level}>")
			i += 1
			continue

		# blockquote -> callout
		if stripped.startswith(">"):
			close_para(); close_list()
			content = stripped.lstrip(">").strip()
			out.append(f'<div class="sa-note">{inline(content)}</div>')
			i += 1
			continue

		# unordered list
		if re.match(r"^[-*]\s+", stripped):
			close_para()
			if not in_list:
				out.append("<ul>")
				in_list = True
			item = re.sub(r"^[-*]\s+", "", stripped)
			out.append(f"<li>{inline(item)}</li>")
			i += 1
			continue

		# blank line
		if not stripped:
			close_para(); close_list()
			i += 1
			continue

		# paragraph
		if not in_para:
			close_list()
			out.append("<p>")
			in_para = True
			out.append(inline(stripped))
		else:
			out.append(" " + inline(stripped))
		i += 1

	close_para()
	close_list()
	flush_table()
	return "\n".join(out)


# --------------------------------------------------------------------------- #
# table of contents
# --------------------------------------------------------------------------- #
def build_toc(md: str) -> list[tuple[str, str, int]]:
	"""Return [(anchor, title, level), ...] from headings."""
	toc: list[tuple[str, str, int]] = []
	for m in re.finditer(r"^(#{1,3})\s+(.+)$", md, re.M):
		level = len(m.group(1))
		title = m.group(2).strip()
		anchor = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")
		toc.append((anchor, title, level))
	return toc


def add_anchors(html: str, toc: list[tuple[str, str, int]]) -> str:
	"""Insert id="<anchor>" on every <hN> tag, in order."""
	idx = 0
	def repl(m):
		nonlocal idx
		if idx < len(toc):
			anchor = toc[idx][0]
			idx += 1
			return f'<{m.group(1)} id="{anchor}">{m.group(2)}</{m.group(1)}>'
		return m.group(0)
	return re.sub(r"<(h[123])>(.+?)</\1>", repl, html)


# --------------------------------------------------------------------------- #
# render
# --------------------------------------------------------------------------- #
def main():
	if not DOC_PATH.exists():
		st.error(f"Document not found: {DOC_PATH}")
		st.stop()

	md = DOC_PATH.read_text(encoding="utf-8")
	# extract the top-level H1 title for the hero
	m = re.match(r"^#\s+(.+?)$", md, re.M)
	title = m.group(1) if m else "Document"

	# strip the original top-level H1 (we replace with a hero)
	md_no_h1 = re.sub(r"^#\s+.+?\n", "", md, count=1, flags=re.M)
	html_body = md_to_html(md_no_h1)
	toc = build_toc(md)
	html_with_ids = add_anchors(html_body, toc)

	# hero (title is doc-specific)
	st.markdown(
		f"""
<div class="sa-wrap">
	<div class="sa-hero">
		<h1>{title}</h1>
		<p>Will It Be Late? — a deep-dive companion to the system
		architecture: data ingestion, feature engineering, model training,
		calibration, threshold tuning, and serving.</p>
	</div>
</div>
""",
		unsafe_allow_html=True,
	)

	# two-column layout: TOC on the right (sticky via CSS)
	left, right = st.columns([3, 1])

	with right:
		st.markdown('<div class="sa-wrap">', unsafe_allow_html=True)
		st.markdown("**Contents**")
		toc_html = ['<div class="sa-toc"><ul>']
		for anchor, title, level in toc:
			cls = ' class="lvl2"' if level >= 2 else ""
			toc_html.append(f'<li{cls}><a href="#{anchor}">{title}</a></li>')
		toc_html.append("</ul></div>")
		st.markdown("\n".join(toc_html), unsafe_allow_html=True)
		st.markdown("</div>", unsafe_allow_html=True)

	with left:
		st.markdown(
			f'<div class="sa-wrap">{html_with_ids}</div>',
			unsafe_allow_html=True,
		)


main()
