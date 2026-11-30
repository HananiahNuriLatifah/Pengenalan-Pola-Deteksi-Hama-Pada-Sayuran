"""Inspect the template docx: styles, fonts, sections, and sample content."""
from docx import Document
from docx.shared import Pt

path = r"C:\Users\User\Documents\Semester5\PengenalanPola\Pengenalan-Pola-Deteksi-Hama-Pada-Sayuran\docs\jadikan_template.docx"
doc = Document(path)

print("=== SECTIONS ===")
for i, sec in enumerate(doc.sections):
    print(f"Section {i}: page={sec.page_width} x {sec.page_height}")
    print(f"  margins: top={sec.top_margin}, bottom={sec.bottom_margin}, left={sec.left_margin}, right={sec.right_margin}")
    print(f"  header_dist={sec.header_distance}, footer_dist={sec.footer_distance}")

print("\n=== STYLES (used or defined) ===")
seen = set()
for p in doc.paragraphs:
    st = p.style
    key = (st.name, st.font.name, st.font.size, st.bold if hasattr(st, 'bold') else None)
    if st.name not in seen:
        seen.add(st.name)
        font = st.font
        print(f"STYLE '{st.name}': font={font.name}, size={font.size}, bold={font.bold}, italic={font.italic}")

print("\n=== PARAGRAPHS (first 60, with style + text preview) ===")
for i, p in enumerate(doc.paragraphs[:60]):
    txt = p.text.strip().replace("\n", " ")
    if txt:
        print(f"[{i}] style='{p.style.name}' align={p.alignment} :: {txt[:110]}")

print(f"\nTotal paragraphs: {len(doc.paragraphs)}")
print(f"Total tables: {len(doc.tables)}")