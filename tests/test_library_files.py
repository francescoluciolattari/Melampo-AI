"""29 December 2026: every source usable -- a whole book read by its headings, in any common format, scans included;
the sites and the publishers by configuration; nothing skipped without saying why."""

import importlib.util
import os
import json
import shutil
import sys
import zipfile
from pathlib import Path

import pytest

from melampo.memory import library_files as lf
from melampo.memory import library_memory as lm
from melampo.memory import literature_connectors as lc
from melampo.memory import sources_index as si

ROOT = Path(__file__).resolve().parents[1]
PAIN = "Pain in the right upper quadrant is the most frequent symptom and is present in most of the patients. "
FEVER = "Fever and leukocytosis accompany it, and the examiner finds an inspiratory arrest on deep palpation. "
poppler = pytest.mark.skipif(not shutil.which("pdftohtml"), reason="poppler not installed")


@pytest.fixture(autouse=True)
def _cache(tmp_path, monkeypatch):
    monkeypatch.setattr(lf, "CACHE", tmp_path / "cache")
    monkeypatch.setattr(lm, "MEMORY", tmp_path / "memory.sqlite")
    lf._MEMORY.clear()


def _source(**kw):
    base = dict(id="src", kind="library", title="S", url="https://example.org", access="open", status="available")
    return si.Source(**{**base, **kw})


def _pdf(path: Path, pages, outline=()):
    """A PDF by hand: pages of (x, y, size, bold, text); ``outline``: (title, page)."""
    objects = ["<< /Type /Catalog /Pages 2 0 R OUT >>", "", "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
               "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >>"]
    kids = []
    for page in pages:
        body = "".join(f"BT /F{2 if bold else 1} {size} Tf {x} {y} Td ({text}) Tj ET\n"
                       for x, y, size, bold, text in page)
        objects.append(f"<< /Length {len(body)} >>\nstream\n{body}endstream")
        objects.append(f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents {len(objects)} 0 R "
                       "/Resources << /Font << /F1 3 0 R /F2 4 0 R >> >> >>")
        kids.append(len(objects))
    objects[1] = f"<< /Type /Pages /Count {len(kids)} /Kids [{' '.join(f'{k} 0 R' for k in kids)}] >>"
    if outline:
        first = len(objects) + 2
        objects[0] = objects[0].replace("OUT", f"/Outlines {first - 1} 0 R")
        objects.append(f"<< /Type /Outlines /First {first} 0 R /Last {first + len(outline) - 1} 0 R "
                       f"/Count {len(outline)} >>")
        for i, (title, page) in enumerate(outline):
            near = (f" /Prev {first + i - 1} 0 R" if i else "") + (
                f" /Next {first + i + 1} 0 R" if i + 1 < len(outline) else "")
            objects.append(f"<< /Title ({title}) /Parent {first - 1} 0 R /Dest [{kids[page - 1]} 0 R /Fit]{near} >>")
    objects[0] = objects[0].replace(" OUT", "")
    out, at = b"%PDF-1.4\n", []
    for n, x in enumerate(objects, 1):
        at.append(len(out))
        out += f"{n} 0 obj\n{x}\nendobj\n".encode("latin-1")
    table = "".join(f"{x:010d} 00000 n \n" for x in at)
    out += (f"xref\n0 {len(at) + 1}\n0000000000 65535 f \n{table}trailer\n<< /Size {len(at) + 1} /Root 1 0 R >>\n"
            f"startxref\n{len(out)}\n%%EOF\n").encode()
    path.write_bytes(out)
    return path


def _column(x, y, text, size=10, width=44):
    rows, row = [], ""
    for w in text.split():
        if len(row) + len(w) > width:
            rows.append(row.strip())
            row = ""
        row += w + " "
    rows.append(row.strip())
    return [(x, y - 12 * i, size, False, r) for i, r in enumerate(rows)]


def _textbook(path: Path, **kw):
    """Two diseases in one file, a running title on every page, two columns, the treatment beside the presentation."""
    head = (200, 770, 8, False, "Diseases of the gallbladder")
    return _pdf(path, [
        [head, (72, 740, 18, True, "Gallstones"), *_column(72, 700, "Stones form in the gallbladder. " * 12)],
        [head, (72, 740, 18, True, "Acute Cholecystitis"), *_column(72, 710, "An inflammation of the wall. " * 2),
         (72, 640, 13, True, "Clinical Features"), *_column(72, 620, PAIN * 3),
         *_column(330, 710, FEVER * 3)],
        [head, (72, 740, 13, True, "Treatment"), *_column(72, 710, "Early cholecystectomy is advised. " * 6),
         (72, 600, 13, True, "Laboratory Findings"), *_column(72, 580, "The white cells are raised. " * 5)],
        [head, (72, 740, 18, True, "Cholangitis"), *_column(72, 700, "Jaundice is part of the triad. " * 12)],
    ], **kw)


@poppler
def test_the_part_of_a_textbook_on_a_disease_is_read_with_its_pages(tmp_path):
    book = lf.read_book(_textbook(tmp_path / "manual.pdf"))
    assert book.pages == 4 and not book.problem
    assert not any(x.text == "Diseases of the gallbladder" for x in book.lines)      # the running title
    [part] = lf.parts_on(book, ["acute cholecystitis"])
    assert (part.heading, part.first_page, part.last_page) == ("Acute Cholecystitis", 2, 3)
    assert [t for t, _ in part.sections] == ["Acute Cholecystitis", "Clinical Features", "Laboratory Findings"]
    text = dict(part.sections)["Clinical Features"]
    assert PAIN.strip() in text and FEVER.strip() in text               # the columns one after the other, not mixed
    assert "cholecystectomy" not in str(part.sections) and "triad" not in str(part.sections)
    assert lf.parts_on(book, ["gout"]) == []


@poppler
def test_the_folder_gives_a_book_for_every_disease_it_holds_and_the_citation_says_where(tmp_path):
    _textbook(tmp_path / "manual.pdf")
    (tmp_path / "manual.yml").write_text("title: A manual of surgery\nlicence: purchased\nyear: 2025\n")
    src = _source(connector="pdf_folder", path=str(tmp_path), research_only=True)
    [doc] = lc.PdfFolder(src).documents("acute cholecystitis", ["acute cholecystitis"])
    assert doc.citation["title"] == "Acute Cholecystitis" and doc.citation["book"] == "A manual of surgery"
    assert doc.citation["pages"] == "2-3" and doc.citation["about"] == "acute cholecystitis"
    assert doc.citation["use"] == "research only" and doc.citation["id"] == "manual.pdf, p. 2-3"
    assert lc.PdfFolder(src).documents("cholangitis", ["cholangitis"])[0].citation["pages"] == "4"


@poppler
def test_the_bookmarks_say_the_parts_when_the_characters_do_not(tmp_path):
    flat = [[(72, 740, 10, False, "Acute Cholecystitis"), *_column(72, 700, PAIN * 4)],
            [(72, 740, 10, False, "Cholangitis"), *_column(72, 700, "Jaundice is part of the triad. " * 12)]]
    assert lf.parts_on(lf.read_book(_pdf(tmp_path / "a.pdf", flat)), ["acute cholecystitis"]) == []
    (tmp_path / "a.yml").write_text("title: A flat book\nparts:\n  acute cholecystitis: 1\n")     # the pages given by hand
    [doc] = lc.PdfFolder(_source(path=str(tmp_path))).documents("acute cholecystitis", ["acute cholecystitis"])
    assert doc.citation["pages"] == "1" and "upper quadrant" in str(doc.sections) and "triad" not in str(doc.sections)
    book = lf.read_book(_pdf(tmp_path / "b.pdf", flat, outline=[("Acute Cholecystitis", 1), ("Cholangitis", 2)]))
    [part] = lf.parts_on(book, ["acute cholecystitis"])
    assert part.last_page == 1 and "triad" not in str(part.sections)


@poppler
def test_what_cannot_be_read_says_why(tmp_path):
    (tmp_path / "broken.pdf").write_bytes(b"%PDF-1.4 nothing")
    (tmp_path / "x.epub").write_bytes(b"not a zip")
    assert lf.read_book(tmp_path / "broken.pdf").problem and lf.read_book(tmp_path / "x.epub").problem
    assert "cannot be opened" in lf.read_book(tmp_path / "missing.pdf").problem


@pytest.mark.skipif(not (shutil.which("pdftoppm") and shutil.which("tesseract")), reason="no recognition here")
def test_a_scanned_page_is_recognised(tmp_path):
    import subprocess

    page = _pdf(tmp_path / "t.pdf", [[(72, 740, 20, True, "Acute Cholecystitis"), *_column(72, 690, PAIN * 4, 14)]])
    subprocess.run(["pdftoppm", "-r", "150", "-jpeg", "-singlefile", str(page), str(tmp_path / "scan")], check=True)
    jpg = (tmp_path / "scan.jpg").read_bytes()
    size = subprocess.run(["pdfinfo", str(page)], capture_output=True, text=True, check=True).stdout
    assert "612" in size
    body = b"q 612 0 0 792 0 0 cm /I Do Q"
    objects = [b"<< /Type /Catalog /Pages 2 0 R >>", b"<< /Type /Pages /Count 1 /Kids [3 0 R] >>",
               b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /XObject << /I 5 0 R "
               b">> >> >>", b"<< /Length %d >>\nstream\n%s\nendstream" % (len(body), body),
               b"<< /Type /XObject /Subtype /Image /Width 1275 /Height 1650 /ColorSpace /DeviceRGB /BitsPerComponent 8 "
               b"/Filter /DCTDecode /Length %d >>\nstream\n%s\nendstream" % (len(jpg), jpg)]
    out, at = b"%PDF-1.4\n", []
    for n, x in enumerate(objects, 1):
        at.append(len(out))
        out += b"%d 0 obj\n%s\nendobj\n" % (n, x)
    xref = len(out)
    out += b"xref\n0 6\n0000000000 65535 f \n" + b"".join(b"%010d 00000 n \n" % a for a in at)
    out += b"trailer\n<< /Size 6 /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % xref
    (tmp_path / "scan.pdf").write_bytes(out)
    book = lf.read_book(tmp_path / "scan.pdf")
    assert book.scanned == 1 and "right upper quadrant" in book.text


def test_the_running_title_of_scanned_pages_does_not_cut_the_text():
    pages = [lf.plain_lines(f"{n} MANUAL OF SURGERY\n\nThe text of page {'abcd'[n]} goes on.\nAnd on.\nAnd on.\nEnd.\n", n)
             for n in range(4)]
    assert any(x.level for x in pages[0])
    kept = lf.without_running_titles(pages)
    assert not any(x.level for x in kept) and "The text of page a goes on." in kept[0].text


def test_a_part_ends_where_another_subject_begins_when_the_headings_have_one_level():
    text = ("Acute cholecystitis\n\nAn inflammation.\n\nSigns and symptoms\n\n" + PAIN * 3 + "\n\nTreatment\n\nSurgery.\n\n"
            "Ascending cholangitis\n\nJaundice is part of the triad.\n\nSigns and symptoms\n\n" + FEVER * 3)
    book = lf.Book("b", pages=1, lines=lf.plain_lines(text))
    [part] = lf.parts_on(book, ["acute cholecystitis"])
    assert "right upper quadrant" in str(part.sections) and "Surgery" not in str(part.sections)
    assert "triad" not in str(part.sections) and "leukocytosis" not in str(part.sections)
    two = lf.plain_lines("\nWord identification in\ndiscourse\n\nThe text.\n")
    assert [(x.text, x.level) for x in two] == [("Word identification in discourse", 2), ("The text.", 0)]
    numbered = lf.levels_by_number([lf.Line(1, "Cholecystitis", 2), lf.Line(1, "5.1 The gallbladder", 2),
                                    lf.Line(1, "text"), lf.Line(1, "5.1.2 Its wall", 3), lf.Line(1, "Label", 2)])
    assert [x.level for x in numbered if x.level] == [1, 2, 3, 4]


def test_epub_word_html_and_text_are_read_by_their_headings(tmp_path):
    chapter = ("<html><head><title>t</title></head><body><nav>menu</nav><h1>Colecistite acuta</h1><h2>Quadro clinico"
               f"</h2><p>{'Il dolore è in ipocondrio destro. ' * 9}</p><h2>Terapia</h2><p>Chirurgica.</p></body></html>")
    with zipfile.ZipFile(tmp_path / "libro.epub", "w") as z:
        z.writestr("META-INF/container.xml", '<container xmlns="urn:c"><rootfiles><rootfile full-path="O/c.opf"/>'
                                             "</rootfiles></container>")
        z.writestr("O/c.opf", '<package xmlns="urn:o" xmlns:dc="urn:dc"><metadata><dc:title>Manuale</dc:title></metadata>'
                              '<manifest><item id="a" href="a%20b.xhtml"/></manifest><spine><itemref idref="a"/></spine>'
                              "</package>")
        z.writestr("O/a b.xhtml", chapter)
    w = 'xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"'
    para = "<w:p>{}<w:r><w:t>{}</w:t></w:r></w:p>"
    style = '<w:pPr><w:pStyle w:val="Titolo{}"/></w:pPr>'
    with zipfile.ZipFile(tmp_path / "dispensa.docx", "w") as z:
        z.writestr("word/document.xml", f"<w:document {w}><w:body>" + para.format(style.format(1), "Colecistite acuta")
                   + para.format(style.format(2), "Quadro clinico") + para.format("", "Il dolore è in ipocondrio. " * 9)
                   + para.format(style.format(2), "Terapia") + para.format("", "Chirurgica.")
                   + "</w:body></w:document>")
    (tmp_path / "pagina.html").write_text(chapter)
    (tmp_path / "note.md").write_text("# Colecistite acuta\n## Quadro clinico\n" + "Il dolore è in ipocondrio. " * 9
                                      + "\n## Terapia\nChirurgica.\n")
    for name in ("libro.epub", "dispensa.docx", "pagina.html", "note.md"):
        book = lf.read_book(tmp_path / name)
        [part] = lf.parts_on(book, ["acute cholecystitis", "colecistite acuta"])
        assert [t for t, _ in part.sections] == ["Quadro clinico"], name
        assert "Chirurgica" not in str(part.sections)
    # an Italian name finds the Italian books; without it they give nothing
    src = _source(connector="pdf_folder", path=str(tmp_path), licence="CC BY 4.0", profiles=True)
    index = si.SourcesIndex([src])
    assert lc.read_sources("acute cholecystitis", ["acute cholecystitis"], index).documents == []
    got = lc.read_sources("acute cholecystitis", ["acute cholecystitis"], index, other_names=["colecistite acuta"])
    assert len(got.documents) == 4


def test_what_was_read_is_kept_and_a_changed_file_is_read_again(tmp_path, monkeypatch):
    path = _textbook(tmp_path / "n.pdf")
    first = lf.read_book(path)
    assert len(list((tmp_path / "cache").iterdir())) == 1
    lf._MEMORY.clear()
    monkeypatch.setattr(lf, "_READERS", {})                             # from the cache, not from the file
    assert lf.read_book(path) == first
    note = tmp_path / "f" / "n.md"
    note.parent.mkdir()
    note.write_text("# A\nGout is here.\n")
    monkeypatch.setattr(lf, "_READERS", {".md": lf._plain})
    memory = lm.LibraryMemory()
    assert memory.keep(note.parent, [(note, "")]) == 1 and memory.keep(note.parent, [(note, "")]) == 0
    note.touch()                                                        # copied again, not changed: not read again
    os.utime(note, (1, 1))
    assert memory.keep(note.parent, [(note, "")]) == 0
    note.write_text("# B\nPodagra, or gout: gout again.\n")
    assert memory.keep(note.parent, [(note, "")]) == 1
    [p] = memory.find(["gout"], note.parent)
    assert (p.heading, p.mentions) == ("B", 2)
    memory.keep(note.parent, [])                                        # a file taken away is forgotten
    assert memory.find(["gout"], note.parent) == [] and memory.documents(note.parent) == []


def test_a_disease_is_found_where_no_title_names_it(tmp_path):
    """30 December 2026: in the differential diagnosis of another disease, in the chapter of a symptom."""
    (tmp_path / "manual.md").write_text(
        "# Approach to abdominal pain\n## The right upper quadrant\nWhen the pain follows a fatty meal and fever is "
        "present, think of acute cholecystitis; an inspiratory arrest speaks for acute cholecystitis.\n"
        "# Peptic ulcer\n## Differential diagnosis\nIn acute cholecystitis the pain is more lateral.\n"
        "# Gout\nA red toe.\n# Index\nAcute cholecystitis 12\n")
    src = _source(connector="pdf_folder", profiles=True, path=str(tmp_path), licence="CC BY 4.0")
    got = lc.read_sources("acute cholecystitis", ["acute cholecystitis"], si.SourcesIndex([src]))
    [doc] = got.documents
    assert doc.citation["title"] == "manual: the passages on acute cholecystitis"
    assert [t for t, _ in doc.sections] == ["Approach to abdominal pain > The right upper quadrant (p. 1)",
                                            "Peptic ulcer > Differential diagnosis (p. 1)"]     # not the index
    assert "red toe" not in str(doc.sections)


def _chapter(title, text, name="Clinical Features"):
    return (f"<book-part-wrapper><book-part><book-part-meta><title-group><title>{title}</title></title-group><pub-date>"
            f"<year>2024</year></pub-date></book-part-meta><body><sec><title>{name}</title><p>{text}</p></sec><sec>"
            "<title>Treatment / Management</title><p>Surgery.</p></sec></body><back><ref-list><ref>x</ref></ref-list>"
            "</back></book-part></book-part-wrapper>")


def test_statpearls_is_read_from_the_archive_never_from_the_site(tmp_path, monkeypatch):
    import io
    import tarfile

    library = _script("open_library")
    data = io.BytesIO()
    with tarfile.open(fileobj=data, mode="w:gz") as tar:
        for name, text in {"b/article-1.nxml": _chapter("Acute Cholecystitis", PAIN * 4),
                           "b/../../article-2.nxml": _chapter("Peptic Ulcer", "Unlike acute cholecystitis, " + FEVER * 3),
                           "b/image.jpg": "x"}.items():
            info = tarfile.TarInfo(name)
            info.size = len(text.encode())
            tar.addfile(info, io.BytesIO(text.encode()))
    data.seek(0)
    folder = tmp_path / "data/private/litarch/statpearls"
    assert library.unpack(data, folder) == 2 and {p.name for p in folder.iterdir()} == {"article-1.nxml",
                                                                                      "article-2.nxml"}
    [book] = library.catalogue("File,Title,Publisher,Publication Date,Accession ID\n"
                               "3d/12/statpearls_NBK430685.tar.gz,StatPearls,SP,2026,NBK430685\n")
    assert (book["accession"], book["file"]) == ("NBK430685", "3d/12/statpearls_NBK430685.tar.gz")
    src = _source(connector="ncbi_bookshelf", profiles=True, query="statpearls", research_only=True)
    index = si.SourcesIndex([src])
    monkeypatch.setattr(lc, "ROOT", tmp_path / "elsewhere")
    assert "open_library.py statpearls" in lc.profile_sources(index, research=True)[1][0].reason
    monkeypatch.setattr(lc, "ROOT", tmp_path)

    def get(url, accept):
        raise AssertionError("the site is never asked")

    got = lc.read_sources("acute cholecystitis", ["acute cholecystitis"], index, research=True, get=get)
    first, second = got.documents
    assert first.citation["title"] == "Acute Cholecystitis" and first.citation["year"] == "2024"
    assert [t for t, _ in first.sections] == ["Clinical Features"] and second.citation["book"] == "Peptic Ulcer"


def test_a_site_is_a_source_by_configuration(tmp_path):
    page = f"<title>x</title><h1>Acute cholecystitis</h1><h2>Symptoms</h2><p>{PAIN * 3}</p><h2>Treatment</h2><p>No.</p>"
    asked = []

    def get(url, accept):
        asked.append(url)
        return {"https://site.org/search?q=acute%20cholecystitis":
                '<a href="/c/acute-cholecystitis">1</a><a href="/about">2</a><a href="/c/gout">3</a>',
                "https://site.org/c/acute-cholecystitis": page,
                "https://site.org/c/gout": f"<h1>Gout</h1><p>{PAIN * 3}</p>"}.get(url, "")

    src = _source(connector="website", profiles=True, query="https://site.org/search?q={disease}", links=r"/c/",
                  licence="CC BY 4.0")
    assert src.problems() == []
    [doc] = lc.Website(src, get).documents("acute cholecystitis", ["acute cholecystitis"])
    assert doc.citation["id"].endswith("/c/acute-cholecystitis") and [t for t, _ in doc.sections] == ["Symptoms"]
    assert not any(u.endswith("/about") for u in asked)
    direct = _source(connector="website", query="https://site.org/c/{slug}", research_only=True)
    assert len(lc.Website(direct, get).documents("Acute cholecystitis", ["Acute cholecystitis"])) == 1
    assert _source(connector="website", query="https://site.org").problems()
    closed = _source(connector="website", profiles=True, query="https://site.org/c/{slug}", licence="all rights")
    use, skipped = lc.profile_sources(si.SourcesIndex([closed]))
    assert use == [] and "not open" in skipped[0].reason


def test_medlineplus_gives_only_the_topic_that_is_the_disease():
    def get(url, accept):
        return ('<nlmSearchResult><list><document url="https://medlineplus.gov/gallbladder.html"><content name="title">'
                'Gallbladder Diseases</content><content name="FullSummary">About.</content></document><document url="u">'
                '<content name="title">&lt;span class="qt0"&gt;Gallstones&lt;/span&gt;</content><content '
                'name="altTitle">Cholelithiasis</content><content name="FullSummary">&lt;p&gt;'
                + PAIN * 3 + "&lt;/p&gt;</content></document></list></nlmSearchResult>")

    src = _source(connector="medlineplus")
    [doc] = lc.MedlinePlus(src, get).documents("cholelithiasis", ["cholelithiasis"])
    assert doc.citation["title"] == "Gallstones" and doc.citation["licence"] == "public domain"
    assert PAIN.strip() in doc.sections[0][1]
    assert lc.MedlinePlus(src, get).documents("cholecystitis", ["cholecystitis"]) == []


def test_a_key_is_named_never_written_and_without_it_the_source_says_so(monkeypatch):
    monkeypatch.delenv("SPRINGER_API_KEY", raising=False)
    src = _source(connector="springer_open", profiles=True, licence="each its own")
    use, skipped = lc.profile_sources(si.SourcesIndex([src]))
    assert use == [] and skipped[0].reason == "key SPRINGER_API_KEY missing"
    assert _source(connector="springer_open", key_env="abc-123-secret").problems()
    monkeypatch.setenv("SPRINGER_API_KEY", "SECRET")

    def article(licence, doi):
        return (f'<article><front><article-meta><article-id pub-id-type="doi">{doi}</article-id><title-group>'
                "<article-title>Acute cholecystitis: a review</article-title></title-group><permissions><license "
                f'href="https://creativecommons.org/licenses/{licence}/4.0/"/></permissions></article-meta></front><body>'
                f"<sec><title>Clinical presentation</title><p>{PAIN * 20}</p></sec></body></article>")

    def get(url, accept):
        assert "api_key=SECRET" in url
        return f"<response><records>{article('by', '10.1/a')}{article('by-nc', '10.1/b')}</records></response>"

    index = si.SourcesIndex([src])
    got = lc.read_sources("acute cholecystitis", ["acute cholecystitis"], index, get=get)
    assert [d.citation["doi"] for d in got.documents] == ["10.1/a"]     # the NC one only for research
    assert "SECRET" not in json.dumps([d.citation for d in got.documents])
    more = lc.read_sources("acute cholecystitis", ["acute cholecystitis"], index, get=get, research=True)
    assert [d.citation.get("use", "") for d in more.documents] == ["", "research only"]


def test_elsevier_is_read_with_a_key_for_research_only(monkeypatch):
    monkeypatch.setenv("ELSEVIER_API_KEY", "K")
    xml = ('<r xmlns:ce="urn:ce"><body><ce:sections><ce:section><ce:section-title>Clinical features</ce:section-title>'
           f"<ce:para>{PAIN * 20}</ce:para></ce:section><ce:section><ce:section-title>Treatment</ce:section-title>"
           "<ce:para>Surgery.</ce:para></ce:section></ce:sections></body></r>")

    def get(url, accept):
        if "europepmc" in url:
            return json.dumps({"resultList": {"result": [{"doi": "10.1016/x", "title": "Acute cholecystitis"},
                                                         {"doi": "10.1016/y", "title": "Gout"}]}})
        assert "10.1016/x" in url and "apiKey=K" in url
        return xml

    [doc] = lc.Elsevier(_source(connector="elsevier"), get).documents("acute cholecystitis", ["acute cholecystitis"])
    assert doc.citation["use"] == "research only" and [t for t, _ in doc.sections] == ["Clinical features"]


def _script(name):
    sys.path.insert(0, str(ROOT / "scripts"))
    spec = importlib.util.spec_from_file_location(name, ROOT / f"scripts/{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_sources_are_tried_at_no_cost_and_no_text_is_written(tmp_path, monkeypatch):
    sc = _script("sources_check")
    folder = tmp_path / "books"
    folder.mkdir()
    (folder / "manual.md").write_text("# Acute cholecystitis\n## Symptoms\n" + PAIN * 4 + "\n# Gout\n" + FEVER * 4)
    (folder / "flat.txt").write_text("a text without any heading. " * 20)
    index = si.SourcesIndex([_source(id="books", connector="pdf_folder", profiles=True, path=str(folder),
                                     licence="CC BY 4.0"),
                             _source(id="keyed", connector="springer_open", profiles=True)], tmp_path / "s.yml")
    index.save()
    monkeypatch.delenv("SPRINGER_API_KEY", raising=False)
    assert sc.main(["--diseases", "acute cholecystitis,asthma", "--index", str(tmp_path / "s.yml"),
                    "--out", str(tmp_path / "out")]) == 0
    data = json.loads((tmp_path / "out" / "sources_check.json").read_text())
    first, second = data["diseases"]
    assert first["documents"] == 1 and first["read"][0]["book"] == "manual" and second["documents"] == 0
    assert first["skipped"] == {"keyed": "key SPRINGER_API_KEY missing"}
    assert {f["file"]: bool(f["problem"]) for f in data["library"]} == {"manual.md": False, "flat.txt": True}
    for name in ("sources_check.json", "sources_check.md"):
        assert "right upper quadrant" not in (tmp_path / "out" / name).read_text()
    # the queue of the common diseases: what is not known at all first
    rows = sc.common()
    assert len(rows) == 141
    known = {r["mondo_id"]: {"disease_id": r["mondo_id"], "manifestations": [{"frequency": 0.5}]} for r in rows[:5]}
    (tmp_path / "curated.json").write_text(json.dumps({"profiles": list(known.values())}))
    assert sc.main(["--common", "--first", "137", "--curated", str(tmp_path / "curated.json"), "--index",
                    str(tmp_path / "s.yml"), "--out", str(tmp_path / "queue")]) == 0
    queue = json.loads((tmp_path / "queue" / "sources_check.json").read_text())["diseases"]
    assert len(queue) == 137 and queue[-1]["known"] == [1, 1] and queue[0]["known"] == [0, 0]


def test_the_mask_takes_a_book_and_tries_the_sources(tmp_path):
    mask = _script("sources_mask")
    index = si.SourcesIndex([_source(id="private", connector="pdf_folder", profiles=True, path=str(tmp_path / "p"),
                                     research_only=True)])
    text = ("# Acute cholecystitis\n## Symptoms\n" + PAIN * 4).encode()
    message, bad = mask.save_pdf(index, {"title": "A <b>manual</b>", "licence": "purchased"}, text, "man ual.md")
    assert not bad and (tmp_path / "p" / "man_ual.md").exists()
    assert mask.save_pdf(index, {"title": "x"}, b"PK..", "x.exe")[1]
    assert mask.save_pdf(index, {"title": "x"}, b"no", "x.epub")[1]
    html = mask.tried(index, {"disease": ["acute cholecystitis"], "research": ["1"]})
    assert "1 testi" in html and "A &lt;b&gt;manual" in html and "right upper quadrant" not in html
    page = mask.page(si.SourcesIndex.load(), {"edit": ["nhs-conditions"]})
    assert 'action="/try"' in page and "conditions/{slug}/" in page and 'name="key_env"' in page


def test_the_private_library_never_goes_to_a_public_repository(tmp_path):
    """The script of the private library, with a ``gh`` that says what it was asked."""
    import subprocess

    said = tmp_path / "said"
    (tmp_path / "gh").write_text(
        "#!/bin/bash\necho \"$*\" >> " + str(said) + "\ncase \"$*\" in\n"
        "  'api user'*) echo someone;;\n  'repo view'*visibility*) echo \"$VISIBILITY\";;\nesac\n")
    (tmp_path / "gh").chmod(0o755)
    book = tmp_path / "a book.pdf"
    book.write_bytes(b"%PDF-1.4")

    def run(visibility, *args):
        import os

        said.write_text("")
        done = subprocess.run(["bash", str(ROOT / "scripts/private_library.sh"), *args], capture_output=True, text=True,
                              env={**os.environ, "PATH": f"{tmp_path}:{os.environ['PATH']}", "VISIBILITY": visibility})
        return done.returncode, said.read_text()

    code, asked = run("PUBLIC", "aggiungi", str(book))
    assert code != 0 and "release upload" not in asked
    code, asked = run("PRIVATE", "aggiungi", str(book))
    assert code == 0 and f"release upload libri {book} --repo someone/Melampo-sources --clobber" in asked
    code, asked = run("PRIVATE", "prova", "acute cholecystitis")
    assert code == 0 and "-f mode=prova -f diseases=acute cholecystitis" in asked
    assert run("PRIVATE", "leggi", "gout", "9")[0] != 0                 # over 5 USD: refused
