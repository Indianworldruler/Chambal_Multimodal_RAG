# Architecture recommendation

Use **M4, with M2 for prose and M3 for diagrams and tables**, as the candidate architecture to test, not as an established local winner. Under the supplied industrial pilot rates and perfect routing, it yields **83.95% weighted accuracy at INR 22,400 per month**. M3 alone yields 81.75% at INR 40,000. The routed gain of 2.20 percentage points comes entirely from sending the 55% text share to the stronger text path. The one-manual experiment must establish whether those advantages transfer to the selected local models.

## Why OCR loses the answer

An exploded view encodes position through a leader's endpoint, a common centreline and the spacing between components. OCR recovers labels such as “49”, “77” and “488a”, often in reading order across several stacks. It does not encode which contour each label touches. In the KWM 1200 exploded view on page 64, ring 488a is drawn between chamber 77 and impeller 49. Compare page 63 before generalising to the KWM 700. For the original question “Which part sits between the impeller and the mechanical seal?”, first identify the model, then trace the relevant stack. Several parts can intervene. A nearby number alone cannot identify a single part.

### Enhanced local architectures (V4.1)

- **M1 – Text only:** layout-aware native text with OCR fallback, MiniLM dense and lexical ranking, intact text conditions and structured printed code rows. No query-time pixels or indexed diagram captions. Explicitly visual spatial requests are not supported by M1.
- **M2 – Text and captions:** M1 plus quality-screened cached figure/page descriptions, vector geometry annotations and indexed spatial OCR/leader records. Query-time answering remains textual.
- **M3 – Enhanced image RAG:** CLIP image retrieval plus semantic/lexical/manual metadata ranking (up to four source pages). Focused image inference, structured table/legend/code evidence and OCR/vector fallbacks are separately disclosed. A narrow visual-only direction check requires the matching figure, recognised labels, agreement on distinct views and image-based support judgement. A text-only judge is not treated as a drawing interpreter. Native prose fallback returns intact, matched source sentences. These checks are fallible, not independent human verification.
- **M4 – Routed enhanced RAG:** explicit modality cues and semantic classification with a conservative text preference on weak ties. Text routes to M2; diagram/table to M3. The route and the executed method are recorded.

These enhanced implementations differ from the original pilot baselines. Comparing them locally is valid only when the differences are disclosed; a structured native fallback is not pure image-model success. Keep V4 and V4.1 results separate.

## Supplied pilot comparison

| Design | Weighted accuracy | Expected correct per 25,000 | Monthly query cost | One-time indexing |
|---|---:|---:|---:|---:|
| M1 | 62.50% | 15,625 | INR 7,500 | INR 4,000 |
| M2 | 77.80% | 19,450 | INR 8,000 | INR 6,622.60 |
| M3 | 81.75% | 20,437.5 | INR 40,000 | INR 9,000 |
| M4 | 83.95% | 20,987.5 | INR 22,400 | Shared indexing cost unspecified |

The case describes 220 manuals, 9,400 pages and 150 pilot questions. Multiplying 9,400 by 31% gives 2,914 diagram pages. M2 indexing therefore costs 4,000 + 2,914 × 0.90 = INR 6,622.60. For each system multiply category accuracy by the original 55%, 30%, 15% mix and sum. Multiply unit price by 25,000 for monthly cost. M3 costs INR 32,000 more per month than M2 for 987.5 additional expected correct answers, or INR 32.41 each. Fractional counts are expectations.

M4 has a blended price of 0.55 × 0.32 + 0.45 × 1.60 = INR 0.896 per question. This assumes perfect classification and excludes router overhead. If a fraction r of diagram questions goes to M2 by mistake, its diagram success rate changes from 78% to 63% on that fraction. Overall accuracy becomes 83.95 − 4.50r percent and monthly cost becomes 22,400 − 9,600r INR. At r = 0.25, accuracy falls to 82.825% and monthly cost to INR 20,000. The sensitivity analysis holds all other routes fixed.

## Grounding and safety

An exploded-view position is a drawing reference. Ordering a seal or fastener using that number as a catalogue number could select the wrong item. The assistant checks citations, exact code/field and table row associations, and supported component relationships. Matching numeric tokens alone is not proof. Focused OCR recovery can assist missing nearby labels without modifying the index. Visual agreement may still be correlated model error; visual-only direction answers require human review. The vision path ties readings to the matching figure and source page. The interface shows the original rendered sheet for inspection. Evidence can support a number elsewhere on the page while contradicting its assignment. A technician must trace the leader or read the applicable row and column.

For a wiring question, confirm the pump, module location and applicable diagram. A standard external SM 113 diagram and an internal FPV diagram describe different configurations. The application displays the manufacturer's isolation and qualified-electrician precautions, with source pages. Mechanical service likewise requires isolation, stopped rotating parts and trained personnel. A generated interpretation cannot authorise work. Unreadable evidence calls for abstention. Model-dependent quantities require the pump designation.

## Local experimental decision

Use a fixed, documented code version and published index. First run 15 questions per approach (five from each category). Then evaluate all 150 questions on all four approaches (600 records). The fixed-seed nested sample defers known development-exposed IDs, including the V4 preliminary sample, but is not a guaranteed independent holdout. Report full-set and known-development-excluded results separately. Do not tune using final evaluation answers and then claim held-out accuracy.

Report provisional answer accuracy, grounded correct rate (all reference citations), category and pilot-mix-weighted accuracy, partial/uncertain/abstained counts, retrieval and citation hits, routing confusion, latency and native/OCR assistance. Source hit does not prove the answer. Grading verifies exact field labels and recognised additional material claims against cited rows where possible; semantic judges remain fallible. Review uncertain and safety-sensitive answers against the original manual. Preserve the raw checkpoint, automatic grades and human review worksheet separately. Do not silently overwrite old results.

### Known limitations and controls

| Risk | Control | Remaining limitation |
|---|---|---|
| Wrong pump model or figure | Exact identity/field matching and cited source inspection | Unrecognised layouts can still fail |
| Misread component label | Indexed OCR, bounded focused recovery and leader evidence | OCR and model readings are not independent proof |
| False visual certainty | Distinct image views, image support judgement, review flag | Complex cable routing and unsupported spatial relations can abstain |
| Numerical reversal | Structured rows and units; abstain on ambiguity | Not every table is supported |
| Incomplete or fabricated answer | Question anchors, source checks, explicit abstention and review | Small models can misinterpret prose |
| Safety | Qualified personnel, isolation, oil/pit precautions where applicable | Never treat generated advice as authorisation to perform work |
| Grading bias | Explicit fields, relationship checks and manual review | Provisional automated metrics can undercount or overcount |
| Resource pressure | One model at a time, checkpointing, no simultaneous evaluations | 8 GB RAM can cause swap and long inference times |

The local experiment covers one 66-page Grundfos manual, not Chambal's 220-manual corpus. Local inference uses no paid API; hardware, electricity and labour costs are not measured. The industrial pilot cost and accuracy assumptions remain separate. Select the final recommendation only after the measured results and human review.
