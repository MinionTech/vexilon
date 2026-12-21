# Ecosystem Map — Agreement Navigator (vexilon)

This is a **draft candidate** ecosystem map following the [Service Design Tools Ecosystem Map](https://servicedesigntools.org/tools/ecosystem-map) approach: it starts with the people using the tool, expands outward to the organizations and services around it, and highlights exchanges, boundaries, and gaps.

![Agreement Navigator (vexilon) concentric-ring ecosystem map](./ecosystem-map.svg)

> [!TIP]
> You can open or download [ecosystem-map.svg](./ecosystem-map.svg) directly for slides, workshops, or non-technical handouts.

---

## Who Is in the Ecosystem

| Layer | Actor / Organization | Role | What Flows |
| :--- | :--- | :--- | :--- |
| **Core Users** | **BCGEU Stewards** | Primary users (mobile/field) | Ask questions and enter grievance intake facts; receive cited answers and draft PDF Forms A/B/C. |
| **Core Users** | **Union Members / Grievors** | Indirect beneficiaries | Do not use the app directly; benefit from faster, better-grounded steward support. |
| **Direct Service** | **Agreement Navigator (`vexilon`)** | Research & drafting assistant | Runs in memory with no database; provides cited quotes and editable draft grievance forms. |
| **Direct Service** | **BCGEU Staff Representatives** | Authority & escalation | Human review and sign-off on grievances. The app explicitly does **not** replace them. |
| **Direct Service** | **Employer / Management (BC Gov)** | Workplace counterparty & policy author | Opposite side of meetings/grievances; also publishes conduct and HR policies included in the library. |
| **Content Sources** | **BCGEU** | Union agreements & forms | Main agreement, wage scales, component agreement, steward resources, and grievance Forms 0/A/B/C. |
| **Content Sources** | **BC Gov MyHR** | Employer policy & benefit docs | Standards of Conduct, STIIP, benefits, flexible work, and workplace accommodation guidance. |
| **Content Sources** | **BC Laws (Civix)** | Provincial legislation | Labour Relations Code, Employment Standards Act, Human Rights Code, OHS Regulation, Workers Compensation Act. |
| **Content Sources** | **Gov Canada (TBS)** | Federal reference guidance | Social media guidance document included for public service reference. |
| **Operations** | **Hugging Face** | Cloud hosting & AI processing | Hosts the live Spaces (`bcgeu/navigator` and `bcgeu/navigator-test`) and runs the AI model that generates responses. |
| **Operations** | **GitHub (`MinionTech/vexilon`)** | Source control & automation | Holds the open-source code, runs automated checks, deploys verified builds, and opens weekly update alerts. |
| **Operations** | **GoatCounter** | Cookieless analytics (PROD only) | Counts anonymous visits and fixed UI feature-usage events on the public dashboard. |
| **Operations** | **Maintainer / Privacy Officer** | Steward of the service | Reviews code and document updates, handles alerts, and serves as Privacy Officer under [PRIVACY.md](../PRIVACY.md). |

*Source counts are derived from [app/data/sources.yaml](../app/data/sources.yaml): 73 registered entries (`statutory`: 48, `resources`: 17, `agreement`: 3, `conduct`: 3, `forms`: 2; types: `bclaws`: 46, `html_selector`: 16, `manual`: 11), plus 4 grievance PDF forms served from `app/public/docs/forms/`.*

---

## Gaps & Open Questions to Confirm

1. **Manual document updates:** All 3 collective agreements and the wage scales are tracked as `type: manual` (11 of 73 entries total), so weekly automated checks do not flag upstream changes to them.
2. **Untracked grievance PDFs:** Grievance Forms 0, A, B, and C are linked in [app/chainlit.md](../app/chainlit.md) with `Ingested: unknown` and are not listed in [app/data/sources.yaml](../app/data/sources.yaml).
3. **Ownership & governance split:** The repository lives under `MinionTech`, while the live Hugging Face Spaces live under `bcgeu/*` and rely on a maintainer-managed `HF_TOKEN` and Privacy Officer role. Worth clarifying if formal adoption proceeds.
4. **External AI boundary:** While the app itself does not store chat history, each query leaves the app to Hugging Face Router under their standard processing terms (documented in [PRIVACY.md](../PRIVACY.md)).
5. **Shop-floor feedback loop:** The only documented feedback/issue channel is GitHub Issues, which may create friction for non-technical stewards or staff reps.

---

## Source References

- [README.md](../README.md) — overview, deployment environments, and quick start
- [PRIVACY.md](../PRIVACY.md) — PIPA compliance framework, ephemeral data flow, and analytics
- [app/SPEC.md](../app/SPEC.md) — product goals, tech stack, and cost estimate
- [app/data/sources.yaml](../app/data/sources.yaml) — authoritative source registry
- [app/chainlit.md](../app/chainlit.md) — in-app Knowledge Base and form links
