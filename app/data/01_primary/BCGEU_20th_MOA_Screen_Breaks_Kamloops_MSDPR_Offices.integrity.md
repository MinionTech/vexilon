# Vexilon Forensic Integrity Audit: BCGEU 20th MOA Screen Breaks Kamloops MSDPR Offices

- **Source PDF:** https://agreements.bcgeu.ca/document/Tm5oMGEvS25EQmM9, committed as `app/public/docs/BCGEU_20th_MOA_Screen_Breaks_Kamloops_MSDPR_Offices.pdf`
- **Source PDF SHA256:** `2dd998aecd2d6303a103426730fed3edfe679d4a32251e4c2eb70875ef8623a9`
- **Extraction:** `pdftotext -layout`, converted by script. No LLM transcription.

## Changed

- The title is the PDF's "Re:" line with the kind of document after it. The date is the "Agreed to Date", moved to the top.
- Lines are joined into paragraphs, and each numbered item starts its own.

## Removed

- The `Docusign Envelope ID` stamp, the parties block, and the signature block.

## Comparison performed

Words (lowercase, punctuation and hyphens removed) in the PDF, read a second time in `pdftotext`'s default order, against the Markdown body plus the removed text.

| Metric | Count |
|--------|-------|
| Words in Markdown body | 187 |
| Words in PDF absent from Markdown and removed text | 0 |
| Words in Markdown absent from PDF | 0 |

Result: PASS (same words, same counts).
