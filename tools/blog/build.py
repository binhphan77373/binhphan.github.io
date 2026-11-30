"""Render the blog's Markdown and TeX to HTML for GitHub Pages."""

from hashlib import sha256
from html import escape
import json
from pathlib import Path
import re
from string import Template
import unicodedata

from latex2mathml.converter import convert
from markdown_it import MarkdownIt
from mdit_py_plugins.dollarmath import dollarmath_plugin
from pygments import highlight
from pygments.formatters import HtmlFormatter
from pygments.lexers import get_lexer_by_name
from pygments.util import ClassNotFound


ROOT = Path(__file__).resolve().parents[2]
CONTENT = ROOT / "content" / "blog"
TEMPLATES = Path(__file__).with_name("templates")
OUTPUT = ROOT / "blog"
ASSET_HASHES = {
    path: sha256((ROOT / "assets" / path).read_bytes()).hexdigest()[:12]
    for path in ("css/stylesheet.css", "css/blog.css", "js/blog.js")
}
MARKDOWN = MarkdownIt("commonmark", {"html": False}).enable("table")
MARKDOWN.use(dollarmath_plugin, allow_labels=False)
CODE_FORMATTER = HtmlFormatter(nowrap=True, classprefix="tok-")
INDEX_DESCRIPTION = (
    "Articles on computer vision, deep learning, and embedded systems, "
    "from image processing and model training to on-device inference."
)


def template(name, **values):
    source = TEMPLATES / f"{name}.html"
    return Template(source.read_text(encoding="utf-8")).substitute(values)


def heading_id(title):
    name = unicodedata.normalize("NFKD", title.lower().replace("đ", "d"))
    ascii_name = name.encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]+", "-", ascii_name).strip("-") or "muc"


def render_math(tex, block):
    mode = "block" if block else "inline"
    opening, body = convert(tex, display=mode).split(">", 1)
    formula = (
        f"{opening}><semantics>{body.removesuffix('</math>')}"
        f'<annotation encoding="application/x-tex">{escape(tex)}</annotation>'
        "</semantics></math>"
    )
    if block:
        return f'<div class="math-block" tabindex="0">{formula}</div>'
    return formula


def math_token(_renderer, tokens, index, _options, _env):
    token = tokens[index]
    return render_math(token.content.strip(), token.type == "math_block")


MARKDOWN.add_render_rule("math_inline", math_token)
MARKDOWN.add_render_rule("math_block", math_token)


def render_code(renderer, tokens, index, options, env):
    token = tokens[index]
    info = token.info.split(maxsplit=1)
    if not info:
        return renderer.fence(tokens, index, options, env)

    language = info[0]
    try:
        lexer = get_lexer_by_name(language, stripnl=False, ensurenl=False)
    except ClassNotFound:
        body = escape(token.content)
    else:
        body = highlight(token.content, lexer, CODE_FORMATTER)

    caption = {"bash": "Terminal", "text": "Output"}.get(language, language)
    return (
        '<figure class="blog-code"><figcaption>'
        f'{escape(caption)} <button class="blog-copy" type="button" hidden>Copy</button>'
        f'</figcaption><pre tabindex="0"><code class="language-{escape(language)}">'
        f"{body}</code></pre></figure>"
    )


MARKDOWN.add_render_rule("fence", render_code)


def render_article(source):
    env = {}
    tokens = MARKDOWN.parse(source, env)
    sections = []
    ids = set()
    for index, token in enumerate(tokens):
        if token.type != "heading_open":
            continue
        title = tokens[index + 1].content
        stem = heading_id(title)
        anchor = stem
        counter = 2
        while anchor in ids:
            anchor = f"{stem}-{counter}"
            counter += 1
        ids.add(anchor)
        token.attrSet("id", anchor)
        if token.tag == "h2":
            sections.append((anchor, title))

    body = MARKDOWN.renderer.render(tokens, MARKDOWN.options, env).strip()
    body = re.sub(r"<table>.*?</table>", r'<div class="blog-table" tabindex="0">\g<0></div>', body, flags=re.S)
    toc = "\n".join(
        f'                                <li><a href="#{anchor}">{escape(title)}</a></li>'
        for anchor, title in sections
    )
    return body, toc


def read_post(post):
    filename = CONTENT / f"{post['slug']}.md"
    title, _, markdown = filename.read_text(encoding="utf-8").partition("\n")
    if not title.startswith("# "):
        raise ValueError(f"Expected a title in {filename}")
    return {**post, "title": title[2:], "markdown": markdown}


def post_url(post, prefix):
    return f"{prefix}{post['slug']}/"


def asset_url(base, path):
    return f"{base}/assets/{path}?v={ASSET_HASHES[path]}"


def render_page(title, description, base, content, og_type):
    return template(
        "page", base=base, title=escape(title), description=escape(description),
        og_type=og_type, content=content, footer=template("footer", base=base).rstrip(),
        stylesheet=asset_url(base, "css/stylesheet.css"),
        blog_css=asset_url(base, "css/blog.css"), blog_js=asset_url(base, "js/blog.js"),
        current=' aria-current="page"' if og_type == "website" else "",
    )


def article_neighbors(posts, index):
    links = []
    group = posts[index]["group"]
    for nearby, direction, relation in ((index - 1, "Previous", "prev"), (index + 1, "Next", "next")):
        if 0 <= nearby < len(posts):
            post = posts[nearby]
            # Continue into the adjacent topic instead of ending each topic in a dead end.
            label = (
                f"{direction} article" if post["group"] is group
                else f"{direction} topic: {post['group']['title']}"
            )
            links.append(
                f'            <a class="blog-neighbor" rel="{relation}" href="{post_url(post, "../")}">\n'
                f'                <span>{escape(label)}</span>\n'
                f'                <strong>{escape(post["title"])}</strong>\n'
                "            </a>"
            )
    return "\n".join(links)


def article_pages(groups):
    posts = [{**post, "group": group} for group in groups for post in group["posts"]]
    for index, post in enumerate(posts):
        group = post["group"]
        body, toc = render_article(post["markdown"])
        content = template(
            "article", group_id=group["id"], group_title=escape(group["title"]),
            title=escape(post["title"]), body=body, toc=toc, neighbors=article_neighbors(posts, index),
        ).rstrip()
        yield OUTPUT / post["slug"] / "index.html", render_page(
            f"{post['title']} | Tech Blog",
            post["description"], "../..", content, "article",
        )


def library_group(group):
    items = [
        f'                            <li data-blog-post>'
        f'<a class="blog-post-link" href="{post_url(post, "./")}" '
        f'aria-labelledby="post-{post["slug"]}-title" aria-describedby="post-{post["slug"]}-summary">\n'
        f'                                <strong id="post-{post["slug"]}-title">{escape(post["title"])}</strong>\n'
        f'                                <p id="post-{post["slug"]}-summary">{escape(post["description"])}</p>\n'
        '                                <span class="blog-post-arrow" aria-hidden="true"></span>\n'
        "                            </a></li>"
        for post in group["posts"]
    ]
    return "\n".join([
        f'                    <section class="blog-group" id="{group["id"]}" aria-labelledby="{group["id"]}-title" data-blog-group>',
        '                        <header class="blog-group-header">',
        f'                            <h2 id="{group["id"]}-title">{escape(group["title"])}</h2>',
        f'                            <p>{escape(group["description"])}</p>',
        "                        </header>",
        '                        <ol class="blog-posts">',
        *items,
        "                        </ol>",
        "                    </section>",
    ])


def index_page(groups):
    links = "\n".join(
        f'                    <li><a href="#{group["id"]}">{escape(group["title"])}</a></li>'
        for group in groups
    )
    content = template(
        "index", group_links=links,
        groups="\n".join(map(library_group, groups)),
    ).rstrip()
    return render_page("Tech Blog — Phan Binh", INDEX_DESCRIPTION, "..", content, "website")


def main():
    groups = json.loads((CONTENT / "catalog.json").read_text(encoding="utf-8"))
    pages = {}
    for group in groups:
        group["posts"] = [read_post(post) for post in group["posts"]]
    pages.update(article_pages(groups))
    pages[OUTPUT / "index.html"] = index_page(groups)
    for file, page in pages.items():
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(page, encoding="utf-8")


if __name__ == "__main__":
    main()
