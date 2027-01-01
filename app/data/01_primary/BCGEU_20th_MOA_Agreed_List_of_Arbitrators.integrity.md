# Vexilon Forensic Integrity Audit: BCGEU 20th MOA Agreed List of Arbitrators

- **Source PDF:** https://agreements.bcgeu.ca/document/Ky9ydGU0Mk5HNjA9, committed as `app/public/docs/BCGEU_20th_MOA_Agreed_List_of_Arbitrators.pdf`
- **Source PDF SHA256:** `d48d0d88e6a7ecd6c8119111ff3c2e8317d91124ca9cc81158dea600e1c52e60`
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
| Words in Markdown body | 983 |
| Words in PDF absent from Markdown and removed text | 0 |
| Words in Markdown absent from PDF | 3 |

Result: PASS (PDF matches; 3 extra words are the repeated "Classification Referee: Formal" label noted below).

## Gaps in the source

Arne Peltz is in Group Two but not in the alphabetical list at the end. The PDF prints two names beside "Classification Referee: Formal"; the Markdown repeats the label for the second.
