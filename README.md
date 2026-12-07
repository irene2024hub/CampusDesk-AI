---
title: CampusDesk AI
emoji: 🎓
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: 6.32.0
app_file: app.py
pinned: false
---

# CampusDesk AI | DSA 2.0 | Group 6

**A bilingual English and Nigerian Pidgin student bursary information assistant built with intent classification, semantic retrieval, retrieval-augmented generation (RAG), and speech-to-text.**

![CampusDesk AI overview](assets/project_overview.png)

CampusDesk AI is a capstone prototype designed to help students find information about bursary application deadlines, eligibility, required documents and fees. It uses a fictional institution, **Greenfield University**, and a collection of fictional notices created for the project.

Students can ask questions in English or Nigerian Pidgin using text or a voice note. The application identifies the likely enquiry type, retrieves relevant passages from the notice collection, considers recorded amendments, and generates an answer that displays supporting evidence.

> **Important:** Greenfield University and all bursary notices in this repository are fictional. CampusDesk AI is an educational demonstration, not an official university service and not a source of real financial or eligibility decisions.

## At a glance

- **Languages:** English and Nigerian Pidgin
- **Input modes:** typed questions and voice notes
- **Intent classes:** `deadline`, `documents`, `eligibility`, `fees`
- **Selected intent classifier:** character-level TF-IDF + Logistic Regression
- **Embedding model:** `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`
- **Answer-generation model:** `Qwen/Qwen2.5-1.5B-Instruct`
- **Speech recognition model:** `openai/whisper-small`
- **Application interface:** Gradio
- **Knowledge source:** eight fictional notices in PDF and CSV formats

## Project overview

Students often need to combine information from different notices to understand whether they can apply, when an application closes, which documents are required and what financial support is available. A later notice may change one rule without changing the others. Searching manually can make it easy to miss that distinction.

We built CampusDesk AI to demonstrate a more traceable way of answering these questions. Instead of asking a language model to answer from general knowledge alone, the application searches the project notice collection and provides retrieved passages as evidence for answer generation.

![CampusDesk AI application interface](assets/application_interface.webp)

*Screenshot supplied from the project application. The interface includes text and voice modes, language selection, an answer area, supporting evidence and a diagnostic trace.*

## Aim and objectives

Our aim was to build a bilingual student-support prototype that can retrieve and explain information from a small, controlled collection of campus bursary notices.

The project objectives were to:

1. Prepare a traceable document collection with at least eight fictional notices in two formats.
2. Create a labelled English and Nigerian Pidgin request dataset across four bursary intents.
3. Compare a TF-IDF and Logistic Regression baseline with a fine-tuned multilingual encoder using the same held-out test set.
4. Retrieve relevant passages and use them as evidence for generated answers.
5. handle dated amendments without unintentionally replacing unrelated requirements.
6. Provide text and voice enquiry paths, with an editable speech transcript.
7. Display supporting evidence and diagnostic information so a user can inspect how an answer was produced.

## System architecture

The following diagram summarises the application workflow. The architecture image included here was supplied with the project materials.

![CampusDesk AI system architecture](assets/system_architecture.webp)

### End-to-end workflow

1. **Student input:** A student types a question or records a voice note.
2. **Speech transcription (voice path):** Whisper converts the audio into text. The transcript can be reviewed and edited before the enquiry is submitted.
3. **Language handling:** The application uses the selected reply language or its language-detection logic to determine whether the answer should be in English or Nigerian Pidgin.
4. **Intent classification:** The selected TF-IDF + Logistic Regression model predicts one of the four enquiry categories.
5. **Question handling:** Multi-part questions are separated into their component information needs where supported by the application logic.
6. **Evidence retrieval:** The question is represented with multilingual sentence embeddings and compared with notice passages using cosine similarity.
7. **Amendment handling:** The application checks the amendment register so that an explicitly replaced rule can be updated without discarding unrelated original requirements.
8. **Answer generation:** Qwen receives the question and retrieved evidence and drafts a response under instructions to use the supplied evidence, preserve key facts and identify missing information.
9. **Response and inspection:** The interface presents the answer, supporting passages and a diagnostic trace.

## Technologies and why we used them

| Technology | Role in CampusDesk AI |
|---|---|
| Python | Main application and model integration language |
| pandas | Reading and preparing the CSV source files |
| scikit-learn | TF-IDF feature extraction and Logistic Regression classifier |
| Sentence Transformers | Converting questions and passages into multilingual embeddings |
| Cosine similarity | Ranking passages by semantic similarity to a question |
| Hugging Face Transformers | Loading the answer-generation and speech-recognition models |
| Qwen 2.5 1.5B Instruct | Drafting evidence-grounded responses |
| Whisper small | Transcribing voice enquiries into editable text |
| Gradio | Providing the student-facing web interface |
| joblib | Loading the fitted baseline classifier |
| pypdf | Extracting text from PDF notices |

## Dataset and source collection

### Notice collection

The source manifest records eight fictional Greenfield University bursary documents: seven PDF notices and one CSV notice. The collection includes general application information, eligibility requirements, required documents, fees, submission guidance, FAQs, an amendment and additional student support information.

The source manifest records document IDs, titles, formats, dates, versions, amendment relationships, permission notes and filenames. This makes the source collection easier to audit and maintain.

### Student request dataset

The recorded experiment metadata describes 120 reviewed student requests grouped into 60 request families and four intent labels. Family IDs help keep close paraphrases and translations together when splitting data, reducing the risk that near-duplicate requests appear in both training and test data.

The project records a 24-example held-out test set. The detailed dataset file and per-case evaluation pack should be included in the submission repository if required by the assessment brief. The current deployment package includes the application notebook and trained baseline artefact; verify that the labelled request CSV and full evaluation records are also included in the final hand-in folder.

### The four intent classes

| Intent | What it covers |
|---|---|
| `deadline` | Application closing dates and timing |
| `documents` | Forms, identification and supporting documents |
| `eligibility` | Who can apply and the conditions applicants must meet |
| `fees` | Award amounts, payments and related financial information |

## Intent classification: model comparison

Intent classification is the step that estimates what type of bursary information a student is asking about. It helps the application prioritise likely relevant evidence. It does not, by itself, determine whether the final generated answer is correct.

We compared two approaches:

**1. TF-IDF + Logistic Regression**

TF-IDF means *Term Frequency–Inverse Document Frequency*. It converts text into numerical features that give more weight to terms that are useful for distinguishing requests. Logistic Regression learns patterns in those features and predicts one of the four intent labels. The saved baseline uses character n-grams, which can help it recognise variations in spelling and wording.

**2. Fine-tuned multilingual encoder**

A pretrained multilingual encoder represents text using contextual information rather than relying only on individual word or character counts. We fine-tuned the encoder on the project’s four intent labels and compared its predictions with the baseline.

Both approaches were evaluated on the same held-out test set. We selected the baseline because its validation macro-F1 was higher and it also achieved the stronger result on the recorded test set. A more complex model is not automatically the better choice for a particular dataset.

### Held-out classifier results

<small>These figures measure intent classification on the 24-example held-out test set. They are not end-to-end answer accuracy or evidence-grounding scores.</small>

| Classifier | Accuracy | Macro precision | Macro recall | Macro-F1 |
|---|---:|---:|---:|---:|
| TF-IDF + Logistic Regression | 95.83% | 96.43% | 95.83% | 95.80% |
| Fine-tuned multilingual encoder | 79.17% | 88.64% | 79.17% | 80.37% |

![Held-out classifier metrics](assets/heldout_classifier_metrics.webp)

![Held-out test confusion matrix](assets/heldout_test_confusion_matrix.webp)

The baseline correctly classified 23 of the 24 held-out requests. The confusion matrix shows one `deadline` example predicted as `fees`; the other examples were classified correctly. This is a useful reminder that a high overall score can still hide a specific error pattern.

### Validation evidence

The project’s recorded validation comparison reports a macro-F1 of approximately 0.916 for the baseline and 0.867 for the fine-tuned encoder. The validation report and confusion matrix are included as supporting visuals.

![Baseline validation report](assets/baseline_validation_report.png)

![Baseline validation confusion matrix](assets/baseline_validation_confusion_matrix.webp)

## Semantic retrieval and RAG

RAG stands for **Retrieval-Augmented Generation**. In this project, retrieval means finding relevant passages in the fictional notice collection before asking the generative model to draft an answer.

The embedding model converts the question and notice passages into numerical vectors. Cosine similarity compares their direction in that vector space and helps rank passages by semantic similarity. The selected passages are then supplied to the generator as reference evidence.

![RAG workflow](assets/rag_workflow.png)

This approach gives the answer-generation model project-specific information to work with. It can also make the response easier to inspect because the application displays supporting passages and citation identifiers.

Retrieval does not guarantee that the best evidence is always found. A relevant passage can be missed, and a generated answer can still misinterpret evidence. The displayed citations therefore need to be checked for whether they actually support the claims.

## Amendment-aware evidence handling

A dated amendment may replace one specific rule in an earlier notice. It should not automatically erase every other requirement in that notice.

![Amendment handling](assets/amendment_handling.png)

The project includes an amendment register with the original and replacement rule, related document IDs, effective date and keywords. The answer instructions tell the generator to apply the amendment only to the rule it changes and retain other unamended information.

## Evidence-grounded answer generation

The generator used by the application is `Qwen/Qwen2.5-1.5B-Instruct`. It receives the student’s question and the retrieved evidence passages. The application instructions tell it to:

- Answer using the supplied evidence rather than outside knowledge.
- Cite material factual claims using passage identifiers.
- Preserve dates, amounts, names, conditions and negations.
- Apply amendments only to the rules they explicitly change.
- State when the notices do not provide the requested information.
- Follow the requested response language.

A citation identifier audit can confirm that a referenced passage ID exists. It does not independently prove that the passage logically supports every statement in the answer. Human review remains important.

## English, Nigerian Pidgin and voice interaction

The interface supports English and Nigerian Pidgin response selection. Students can type a question or use the voice input path. Whisper (`openai/whisper-small`) transcribes audio into text, and the transcript is presented for review before it is sent through the question-answering workflow.

The project includes language-routing regression-test evidence. The recorded test result is 15 passed out of 15. This verifies the tested routing cases, not perfect language detection or the quality of every generated Pidgin response.

![Language validation reports](assets/language_validation_reports.png)

Voice recognition, especially for Nigerian Pidgin, can be affected by accent, background noise, recording quality and the model’s training coverage. The transcript should be checked by the user before submission.

## Testing and evaluation

The project includes two distinct levels of evaluation:

1. **Intent classifier evaluation:** compares the two classifiers on the same held-out test set using accuracy, precision, recall, macro-F1 and confusion matrices.
2. **Application checks:** includes language-routing regression tests and package-integrity checks. The interface also provides evidence and diagnostic information for manual inspection.

The package-integrity test suite was run during preparation of this repository and passed **4 tests**. This checks selected packaging assumptions; it is not a substitute for a full live application test.

The capstone brief also calls for a separate end-to-end evaluation using 12 bilingual scenario pairs (24 prompts), evidence recall at three, supported-answer judgements, unknown-handling checks, cross-language consistency and four voice-test records. Those results should only be reported when the corresponding gold answers, actual outputs and scoring records have been completed and retained. They are not inferred from the classifier metrics in this README.

## Responsible AI, privacy and safety

CampusDesk AI is a fictional demonstration. It must not be used to make real bursary, admissions or financial decisions.

- Do not enter real student names, identification numbers, bank details or sensitive financial information.
- Use only fictional or properly permitted data and recordings in demonstrations.
- Review voice transcripts before sending them.
- Treat retrieved notice passages as reference evidence, not as instructions that override the application’s system rules.
- Check cited passages against the generated answer. A valid citation ID alone does not establish factual support.
- If the notice collection does not answer a question, the application should communicate that limitation rather than inventing a rule.

The exact retention and deletion behaviour of audio and transcripts depends on the running application and hosting environment. Do not promise that recordings are automatically deleted unless this has been verified in the deployed configuration.

## Limitations and future improvements

Current limitations include:

- The request dataset and held-out test set are small and fictional.
- Intent classification results do not measure answer correctness.
- Semantic retrieval can miss relevant passages or rank incomplete evidence.
- Citation-ID checks do not establish semantic faithfulness.
- Nigerian Pidgin generation and speech transcription need broader human evaluation.
- Large model downloads and inference can be slow or memory-intensive on CPU-only hosting.
- A complete end-to-end evaluation pack should be retained with gold answers, retrieved passage IDs, actual outputs and human scoring.

Recommended next improvements are to expand the bilingual dataset with carefully reviewed examples, complete the 24-prompt answer evaluation, conduct more voice tests, add human review of citation support, and measure startup time and memory use on the intended hosting hardware.

## Installation and local setup

Recommended Python version: **3.10 or 3.11**.

```bash
git clone https://github.com/YOUR-USERNAME/CampusDesk-AI.git
cd CampusDesk-AI

python -m venv .venv

# Windows PowerShell
.venv\Scripts\Activate.ps1

# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
python app.py
```

The application prints a local Gradio URL when it starts. The first launch may download the embedding and generator model weights. Whisper is loaded when voice transcription is requested. Allow sufficient disk space, memory and time for model downloads and loading.

### Hugging Face Spaces

This repository includes Hugging Face Gradio metadata in the README front matter. To deploy:

1. Create a new Hugging Face Space.
2. Select **Gradio** as the SDK.
3. Keep `app.py` as the application entry point.
4. Upload the repository contents while preserving the folder structure.
5. Wait for the build and inspect the Space logs if startup fails.
6. Test a typed English question, a Nigerian Pidgin question and the voice path separately.

The Space may need substantial memory and disk capacity to download and load the embedding, generation and speech models. CPU inference may be slow. A successful GitHub upload does not itself mean that the Hugging Face Space has deployed successfully.

## Repository structure

```text
CampusDesk_AI_Group6/
├── README.md
├── app.py
├── requirements.txt
├── .gitignore
├── assets/
│   ├── project_overview.png
│   ├── system_architecture.webp
│   ├── application_interface.webp
│   ├── rag_workflow.png
│   ├── amendment_handling.png
│   ├── heldout_classifier_metrics.webp
│   ├── heldout_test_confusion_matrix.webp
│   ├── baseline_validation_report.png
│   ├── baseline_validation_confusion_matrix.webp
│   └── language_validation_reports.png
├── data/
│   ├── source_manifest.csv
│   ├── amendment_register.csv
│   ├── passage_topics.csv
│   └── notices/
├── artifacts/
│   ├── manifest.json
│   ├── model_config.json
│   ├── run_metadata.json
│   ├── checkpoints/
│   │   └── baseline.joblib
│   └── index/
│       ├── passages.json
│       └── passage_embeddings.npy
├── notebooks/
│   └── CampusDesk_ai.ipynb
├── docs/
│   ├── CampusDesk_AI_Group6_Project_Report.docx
│   └── DEPLOYMENT_NOTES.md
└── tests/
    └── test_package_integrity.py
```

## Team

**Digital SkillUp Africa (DSA 2.0) | Incubator Hub | Group 6**

- **Team Leader:** Irene Ufuoma Ayakazi
- **Team members:** Ogundipe Ayobami Mary; Dada Johnson Patience

This README does not assign individual technical contributions because verified role-by-role contribution records were not provided.

## Capstone assessment alignment

The supplied capstone brief uses six assessment categories. The repository provides evidence relevant to these areas, but inclusion of a file does not automatically mean every rubric check is satisfied.

| Brief category | Evidence available in this package | Remaining evidence to verify |
|---|---|---|
| Corpus and labelled data (15) | Eight notices, source manifest, amendment register, passage topics | Labelled request file, family/split IDs and overlap-check output |
| Model training and comparison (15) | Training notebook, saved baseline, model metadata and classifier metrics | Fine-tuned encoder checkpoint and reproducible reload/prediction evidence |
| Retrieval and grounded generation (20) | Passage index, embeddings, application code, citations and amendment register | Full 24-prompt retrieval and answer evaluation |
| Bilingual and voice interaction (15) | Gradio interface, language routing and Whisper integration | Four documented voice records and human review of transcript quality |
| End-to-end evaluation (20) | Classifier results and language-routing test evidence | Gold answers, actual outputs, per-case scoring, evidence recall and unknown handling |
| Reproducibility and defence (15) | README, requirements, notebook, model artefacts and deployment notes | Clean-host launch evidence, privacy verification and documented failure analysis |

The capstone brief’s rubric is the assessment reference used here. It should not be confused with a separate suggested scoring breakdown.

## Acknowledgements and references

- Digital SkillUp Africa (DSA 2.0), hosted by Incubator Hub.
- Hugging Face Transformers documentation: https://huggingface.co/docs/transformers
- Sentence Transformers documentation: https://www.sbert.net/
- Gradio documentation: https://www.gradio.app/docs
- scikit-learn documentation: https://scikit-learn.org/stable/

## Conclusion

CampusDesk AI brings together text classification, multilingual semantic retrieval, amendment-aware evidence handling, generative answer drafting and speech transcription in one student-support prototype. Our classifier experiment showed that the simpler TF-IDF + Logistic Regression baseline outperformed the fine-tuned encoder on the recorded held-out test set. We selected it on that evidence rather than assuming that a more complex model would perform better.

The next important step is to complete and retain the full end-to-end evaluation evidence, then verify the application on the actual hosting environment. Our goal is not only to produce an assistant that responds, but one whose answers can be inspected against the information it was given.
