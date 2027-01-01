# Vexilon Forensic Integrity Audit: BCGEU 20th MOA MSDPR Equity Internship

- **Source PDF:** https://agreements.bcgeu.ca/document/cjJpR0JYMEQrbkk9, committed as `app/public/docs/BCGEU_20th_MOA_MSDPR_Equity_Internship.pdf`
- **Source PDF SHA256:** `b22e34ce1f5c9e5b98ae3f2e8787b28685d48d5e831eebd8e72ce09d7da4d0b2`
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
| Words in Markdown body | 509 |
| Words in PDF absent from Markdown and removed text | 0 |
| Words in Markdown absent from PDF | 0 |

Result: PASS (same words, same counts).
