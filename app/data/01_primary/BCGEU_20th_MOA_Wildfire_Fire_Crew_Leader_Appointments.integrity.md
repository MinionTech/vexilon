# Vexilon Forensic Integrity Audit: BCGEU 20th MOA Wildfire Fire Crew Leader Appointments

- **Source PDF:** https://agreements.bcgeu.ca/document/TVpWY095UzVoRU09, committed as `app/public/docs/BCGEU_20th_MOA_Wildfire_Fire_Crew_Leader_Appointments.pdf`
- **Source PDF SHA256:** `26068815745b85d0766a877518d9804c7560fc723ee66d9969bd67df97694c41`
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
| Words in Markdown body | 499 |
| Words in PDF absent from Markdown and removed text | 0 |
| Words in Markdown absent from PDF | 0 |

Result: PASS (same words, same counts).

## Gaps in the source

Item 1 says that a list of employees will be attached as an appendix. The PDF does not contain it.
