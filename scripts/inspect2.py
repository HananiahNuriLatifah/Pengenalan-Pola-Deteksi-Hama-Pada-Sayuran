from docx import Document
path = r"C:\Users\User\Documents\Semester5\PengenalanPola\Pengenalan-Pola-Deteksi-Hama-Pada-Sayuran\docs\jadikan_template.docx"
doc = Document(path)
sec = doc.sections[0]
print("headers", len(sec.header.paragraphs), [p.text[:60] for p in sec.header.paragraphs[:5]])
print("footers", len(sec.footer.paragraphs), [p.text[:60] for p in sec.footer.paragraphs[:5]])
print("styles:", [s.name for s in doc.styles if s.type and 'Heading' in s.name or s.name in ('Normal','List Paragraph','Caption')][:30])
# check table styles
for t in doc.tables[:1]:
    print("table rows", len(t.rows), "cols", len(t.rows[0].cells))
    print("cell0", t.rows[0].cells[0].text[:40])
# check all paragraphs with runs font details
for i,p in enumerate(doc.paragraphs[:15]):
    for r in p.runs[:2]:
        print(i, p.style.name, repr(r.text[:30]), r.font.name, r.font.size, r.bold)