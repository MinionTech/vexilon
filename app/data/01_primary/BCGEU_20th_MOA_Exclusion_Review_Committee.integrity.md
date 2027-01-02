# Vexilon Forensic Integrity Audit: BCGEU 20th MOA Exclusion Review Committee

- **Source PDF:** https://agreements.bcgeu.ca/document/TnJHb3JTa2ZTM2s9, committed as `app/public/docs/BCGEU_20th_MOA_Exclusion_Review_Committee.pdf`
- **Source PDF SHA256:** `c6af647407586e96d4a10e74a1d9105ccb6e962feca37f19560689d0ee5c10ff`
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
| Words in Markdown body | 836 |
| Words in PDF absent from Markdown and removed text | 0 |
| Words in Markdown absent from PDF | 0 |

Result: PASS (same words, same counts).
