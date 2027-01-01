# Vexilon Forensic Integrity Audit: BCGEU 20th LOA Dedicated Remote Position Assessment

- **Source PDF:** https://agreements.bcgeu.ca/document/bjZYNC9uU0NHSmc9, committed as `app/public/docs/BCGEU_20th_LOA_Dedicated_Remote_Position_Assessment.pdf`
- **Source PDF SHA256:** `fbdfe2c6c1adc0cabfaa8a497659e275744ec1d70ab27b1f761b76b266a0dc91`
- **Extraction:** `pdftotext -layout`, converted by script. No LLM transcription.

## Changed

- The title is the PDF's "Re:" line with the kind of document after it. The date is the date of the letter, moved to the top.
- Lines are joined into paragraphs, and each numbered item starts its own.

## Removed

- The `Docusign Envelope ID` stamp, the parties block and the address block, and the signature block.

## Comparison performed

Words (lowercase, punctuation and hyphens removed) in the PDF, read a second time in `pdftotext`'s default order, against the Markdown body plus the removed text.

| Metric | Count |
|--------|-------|
| Words in Markdown body | 230 |
| Words in PDF absent from Markdown and removed text | 0 |
| Words in Markdown absent from PDF | 0 |

Result: PASS (same words, same counts).
