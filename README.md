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

**A bilingual English and Nigerian Pidgin student bursary information assistant powered by intent classification, semantic retrieval, Retrieval-Augmented Generation (RAG), and speech-to-text technology.**

![CampusDesk AI overview](assets/project_overview.png)

CampusDesk AI is a capstone project developed to help students access important information about bursary applications, including deadlines, eligibility requirements, required documents, and application fees.

The project uses a fictional institution, **Greenfield University**, and a collection of fictional bursary notices developed specifically for this demonstration.

Students can interact with CampusDesk AI in English or Nigerian Pidgin through typed questions or voice recordings. The system identifies the likely intent behind each question, searches the available notices for relevant information, considers recorded amendments, and generates a response supported by retrieved evidence.

> **Important:** Greenfield University and all bursary notices used in this project are fictional. CampusDesk AI is an educational prototype, not an official university service. It must not be used to make real financial, bursary, or eligibility decisions.

## At a glance

- **Languages:** English and Nigerian Pidgin
- **Input modes:** Typed questions and voice notes
- **Intent classes:** `deadline`, `documents`, `eligibility`, `fees`
- **Selected intent classifier:** Character-level TF-IDF + Logistic Regression
- **Embedding model:** `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`
- **Answer-generation model:** `Qwen/Qwen2.5-1.5B-Instruct`
- **Speech recognition model:** `openai/whisper-small`
- **Application interface:** Gradio
- **Knowledge source:** Eight fictional notices in PDF and CSV formats

## Project overview

Students often need information from different notices before they can understand whether they qualify for a bursary, when applications close, which documents they must submit, and what financial support is available.

The challenge is that information may be spread across several documents. Sometimes, a later notice changes one requirement while leaving the other requirements unchanged. Finding and interpreting these updates manually can be difficult, especially when students are unsure which information is still valid.

CampusDesk AI was developed to demonstrate how artificial intelligence can make this process more accessible and easier to follow.

Rather than relying on a language model's general knowledge alone, the application searches a controlled collection of project notices and provides relevant passages as evidence before generating an answer.

![CampusDesk AI application interface](assets/application_interface.webp)

*Screenshot of the CampusDesk AI application interface. It includes text and voice input, language selection, an answer area, supporting evidence, and a diagnostic trace.*

## Aim and objectives

The main aim of this project was to develop a bilingual student-support prototype that can retrieve, interpret, and explain information from a controlled collection of campus bursary notices.

The project objectives were to:

1. Prepare a traceable document collection containing at least eight fictional notices in two formats.
2. Develop a labelled English and Nigerian Pidgin request dataset covering four bursary-related intent categories.
3. Compare a TF-IDF and Logistic Regression baseline with a fine-tuned multilingual encoder using the same held-out test set.
4. Retrieve relevant passages from the notice collection and use them as evidence for generated answers.
5. Handle dated amendments without unintentionally replacing requirements that have not been changed.
6. Provide text and voice enquiry options, including an editable speech transcript.
7. Display supporting evidence and diagnostic information so users can inspect how an answer was produced.

## System architecture

The diagram below provides an overview of the main components and how information moves through the CampusDesk AI application. The architecture image was supplied with the project materials.

![CampusDesk AI system architecture](assets/system_architecture.webp)

### End-to-end workflow

1. **Student input:** A student enters a question by typing or recording a voice note.
2. **Speech transcription (voice path):** Whisper converts the recorded audio into text. The student can review and edit the transcript before submitting the question.
3. **Language handling:** The application uses its language-detection logic or the student's selected reply language to determine whether the response should be in English or Nigerian Pidgin.
4. **Intent classification:** The selected TF-IDF + Logistic Regression classifier predicts the likely enquiry category from the four supported intent classes.
5. **Question handling:** Where supported by the application logic, multi-part questions are separated into their individual information needs.
6. **Evidence retrieval:** The question is converted into a multilingual sentence embedding and compared with the notice passages using cosine similarity.
7. **Amendment handling:** The application checks the amendment register to identify rules that have been explicitly updated, while retaining other requirements that remain unchanged.
8. **Answer generation:** Qwen receives the student's question and the retrieved evidence. It generates a response using instructions to rely on the supplied information, preserve important facts, and identify information that is unavailable.
9. **Response and inspection:** The application displays the generated answer, supporting passages, and diagnostic information for further inspection.

## Technologies and why we used them

| Technology | Role in CampusDesk AI |
|---|---|
| Python | Main programming language used to build the application and integrate the models |
| pandas | Reading and preparing CSV source files |
| scikit-learn | TF-IDF feature extraction and Logistic Regression classification |
| Sentence Transformers | Converting questions and notice passages into multilingual numerical embeddings |
| Cosine similarity | Comparing and ranking passages according to their semantic similarity to a question |
| Hugging Face Transformers | Loading the answer-generation and speech-recognition models |
| Qwen 2.5 1.5B Instruct | Generating responses using the retrieved evidence |
| Whisper small | Converting voice enquiries into editable text |
| Gradio | Building the interactive web application |
| joblib | Loading the trained baseline classifier |
| pypdf | Extracting text from PDF notices |

## Dataset and source collection

### Notice collection

The project source manifest contains eight fictional Greenfield University bursary documents: seven PDF notices and one CSV notice.

Together, these documents provide information about general application procedures, eligibility requirements, required documents, fees, submission guidance, frequently asked questions, amendments, and additional student support information.

The source manifest records important details such as document IDs, titles, formats, dates, versions, amendment relationships, permission notes, and filenames. This provides a structured way to identify and trace the information used by the application.

### Student request dataset

The recorded experiment metadata describes 120 reviewed student requests, grouped into 60 request families and four intent categories.

The dataset contains English and Nigerian Pidgin examples. Family IDs are used to keep closely related paraphrases and translations together when splitting the data. This helps reduce the risk of similar requests appearing in both the training and test sets.

The project records a 24-example held-out test set.

The detailed dataset file and per-case evaluation pack should be included in the submission repository where required by the assessment brief. The current deployment package includes the application notebook and trained baseline artefact. The labelled request CSV and complete evaluation records should also be checked before final submission.

### The four intent classes

| Intent | What it covers |
|---|---|
| `deadline` | Application closing dates and other application timing information |
| `documents` | Application forms, identification, and supporting documents |
| `eligibility` | Who can apply and the conditions applicants must meet |
| `fees` | Award amounts, payments, application fees, and related financial information |

## Intent classification: model comparison

Intent classification is the process of identifying the likely category of a student's question.

For example, when a student asks about the application deadline, the classifier should recognise that the enquiry relates to the `deadline` category. This helps the application identify the type of information being requested and prioritise relevant evidence.

However, intent classification does not determine whether the final generated answer is correct. It is one component of the complete question-answering process.

We compared two approaches:

**1. TF-IDF + Logistic Regression**

TF-IDF means *Term Frequency–Inverse Document Frequency*. It is a technique for converting text into numerical features that represent how important particular terms are within a collection of documents.

Logistic Regression learns patterns from these numerical features and uses them to predict one of the four intent categories.

The saved baseline model uses character-level n-grams. This allows it to learn patterns from sequences of characters, which can be useful when recognising variations in spelling, wording, and short expressions.

**2. Fine-tuned multilingual encoder**

A pretrained multilingual encoder processes text using contextual information. Unlike a traditional TF-IDF approach, it can represent words and expressions in relation to the surrounding text.

We fine-tuned the encoder using the project's four intent categories and evaluated its predictions against the baseline classifier.

Both models were evaluated using the same held-out test set to support a fair comparison.

Based on the recorded validation and test results, we selected the TF-IDF + Logistic Regression baseline because it achieved a higher validation macro-F1 score and also performed better on the recorded held-out test set.

This result demonstrates that a more complex model is not automatically the better choice for every dataset. Model selection should be based on evaluation evidence and the requirements of the task.

### Held-out classifier results

*These metrics measure intent classification performance on the 24-example held-out test set. They do not measure the accuracy of the complete assistant or the correctness of its generated answers.*

| Classifier | Accuracy | Macro precision | Macro recall | Macro-F1 |
|---|---:|---:|---:|---:|
| TF-IDF + Logistic Regression | 95.83% | 96.43% | 95.83% | 95.80% |
| Fine-tuned multilingual encoder | 79.17% | 88.64% | 79.17% | 80.37% |

![Held-out classifier metrics](assets/heldout_classifier_metrics.webp)

![Held-out test confusion matrix](assets/heldout_test_confusion_matrix.webp)

The TF-IDF + Logistic Regression baseline correctly classified 23 out of the 24 held-out requests.

The confusion matrix shows that one request belonging to the `deadline` category was incorrectly predicted as `fees`. The remaining requests were classified correctly.

Although the baseline achieved a strong overall result, this individual error is worth noting. It shows why evaluation should involve more than looking at accuracy alone. Examining the confusion matrix helps identify the types of mistakes a model makes.

### Validation evidence

The recorded validation comparison reports a macro-F1 score of approximately 0.916 for the baseline classifier and 0.867 for the fine-tuned multilingual encoder.

The following visuals provide additional evidence from the baseline validation evaluation.

![Baseline validation report](assets/baseline_validation_report.png)

![Baseline validation confusion matrix](assets/baseline_validation_confusion_matrix.webp)

## Semantic retrieval and RAG

RAG stands for **Retrieval-Augmented Generation**.

In simple terms, RAG allows an application to search for relevant information before asking a generative AI model to produce an answer.

For CampusDesk AI, this means the application does not rely on the language model's general knowledge alone. It first searches the fictional bursary notice collection for information related to the student's question.

The embedding model converts both the question and the notice passages into numerical vectors. These vectors represent the semantic meaning of the text.

Cosine similarity is then used to compare the vectors and rank the notice passages according to how closely their meanings relate to the question.

The most relevant retrieved passages are supplied to the answer-generation model as reference evidence.

![RAG workflow](assets/rag_workflow.png)

This approach gives the generative model access to information specific to the project. It also makes the answer easier to inspect because the application displays supporting passages and their citation identifiers.

However, retrieval does not guarantee that the correct evidence will always be found. A relevant passage may be missed, or the generator may misunderstand information that has been retrieved.

For this reason, citations should be checked to confirm that the supporting passages actually justify the claims made in the generated response.

## Amendment-aware evidence handling

Information in official notices can change over time. For example, a university may publish a new notice that changes an application deadline while leaving the eligibility requirements and required documents unchanged.

An AI assistant must be able to recognise the specific rule that has changed without treating the entire earlier notice as invalid.

![Amendment handling](assets/amendment_handling.png)

CampusDesk AI includes an amendment register that records the original rule, replacement rule, related document IDs, effective date, and relevant keywords.

The application uses this information to guide answer generation. Its instructions require the model to apply an amendment only to the requirement it explicitly changes while retaining other information that has not been amended.

This is important because students need answers that reflect the latest applicable information without losing other valid requirements.

## Evidence-grounded answer generation

The answer-generation model used by the application is `Qwen/Qwen2.5-1.5B-Instruct`.

After retrieving relevant passages, the application sends the student's question and the supporting evidence to Qwen. The model then generates a response based on the information provided.

The application instructions guide the model to:

- Answer using the supplied evidence rather than relying on outside knowledge.
- Cite important factual claims using the retrieved passage identifiers.
- Preserve important details such as dates, amounts, names, conditions, and negations.
- Apply amendments only to the specific rules they explicitly change.
- State clearly when the available notices do not contain the requested information.
- Follow the requested response language.

The application also includes a citation identifier audit. This checks whether a citation ID used in a response exists in the available passage collection.

However, confirming that a citation ID exists does not automatically prove that the passage supports every statement in the answer. Human review is still necessary to assess whether the generated response is factually supported by its cited evidence.

## English, Nigerian Pidgin and voice interaction

CampusDesk AI supports English and Nigerian Pidgin to make bursary information more accessible to students with different language preferences.

Students can type their questions or use the voice input option. The speech-recognition component uses Whisper (`openai/whisper-small`) to convert audio into text.

Before the question is submitted to the main question-answering workflow, the transcript is presented for review and editing.

The project also includes language-routing regression tests. The recorded test result was **15 passed out of 15**.

This confirms that the tested language-routing cases passed. It does not establish perfect language detection or guarantee that every generated Nigerian Pidgin response will be complete, natural, and accurate.

![Language validation reports](assets/language_validation_reports.png)

Voice recognition, particularly for Nigerian Pidgin, can be affected by accent, pronunciation, background noise, recording quality, and the speech model's training coverage.

For this reason, users should review the generated transcript before submitting a voice enquiry.

## Testing and evaluation

The project uses two distinct levels of evaluation:

1. **Intent classifier evaluation:** Both classifiers are compared using the same held-out test set. Evaluation metrics include accuracy, precision, recall, macro-F1, and confusion matrices.
2. **Application checks:** These include language-routing regression tests and package-integrity checks. The application also provides retrieved evidence and diagnostic information for manual inspection.

The package-integrity test suite was run during repository preparation and passed **4 tests**.

These checks help verify selected packaging assumptions. They should not be interpreted as proof that every application feature works correctly or that the complete assistant has achieved a particular level of answer accuracy.

A separate end-to-end evaluation is needed to assess the quality of generated answers, retrieval relevance, citation support, language quality, and voice interaction.

## Responsible AI, privacy and safety

CampusDesk AI is a fictional educational demonstration. It must not be used to make real bursary, admission, or financial decisions.

The project follows several important responsible AI considerations:

- Do not enter real student names, identification numbers, bank details, or sensitive financial information.
- Use only fictional or properly permitted data and recordings during demonstrations.
- Review voice transcripts before submitting them.
- Treat retrieved notice passages as reference evidence, not as instructions that override the application's system rules.
- Check cited passages against the generated answer. A valid citation ID alone does not establish factual support.
- When the available notice collection does not contain the requested information, the application should communicate that limitation rather than inventing a rule.

The exact retention and deletion behaviour of audio recordings and transcripts depends on the running application and its hosting environment.

## Limitations and future improvements

Although CampusDesk AI demonstrates how several AI technologies can work together in a student-support application, there are areas that require further improvement and evaluation.

Current limitations include:

- The student request dataset and held-out test set are relatively small and fictional.
- Intent classification results do not measure the correctness of generated answers.
- Semantic retrieval may miss relevant passages or rank incomplete evidence.
- Citation ID checks do not independently establish whether an answer is supported by its cited passages.
- Nigerian Pidgin response generation and speech transcription require broader human evaluation.
- Large model downloads and inference may be slow or memory-intensive on CPU-only hosting environments.
- A complete end-to-end evaluation pack should be retained, including reference answers, retrieved passage IDs, actual application responses, and human evaluation scores.

Recommended future improvements include expanding the bilingual dataset with carefully reviewed examples, completing the 24-prompt answer evaluation, conducting additional voice tests, introducing human review of citation support, and measuring application startup time and memory usage on the intended hosting hardware.


## Installation and Local Setup

**Recommended Python version:** Python 3.10 or 3.11.

The complete CampusDesk AI source code, project files, documentation, and supporting resources are available in the [CampusDesk AI GitHub repository](https://github.com/irene2024hub/CampusDesk-AI).

To download and run the application on your local machine, follow these steps.

### 1. Clone the Repository

Open your terminal or command prompt and run:

```bash
git clone https://github.com/irene2024hub/CampusDesk-AI.git
cd CampusDesk-AI
```

### 2. Create a Virtual Environment

A virtual environment keeps the project's Python dependencies separate from other Python projects on your computer.

```bash
python -m venv .venv
```

### 3. Activate the Virtual Environment

**Windows PowerShell:**

```powershell
.venv\Scripts\Activate.ps1
```

**macOS / Linux:**

```bash
source .venv/bin/activate
```

### 4. Install the Required Dependencies

Install the packages listed in the project's requirements file:

```bash
pip install -r requirements.txt
```

### 5. Launch the Application

Start CampusDesk AI by running:

```bash
python app.py
```

Once the application starts successfully, Gradio will display a local URL in the terminal. Open that URL in your web browser to access the application.

### Important Notes on Model Downloads and Performance

During the first launch, the application may download the required embedding and text-generation model weights. The Whisper speech-recognition model is loaded when a user requests voice transcription.

The initial setup may therefore take some time, depending on your internet connection, available storage, memory, and processing capacity. Machines with limited resources may experience slower model loading and response generation.

## Accessing CampusDesk AI Through Google Colab and Gradio

CampusDesk AI was developed and tested in Google Colab. The application uses Gradio to provide a web-based interface that allows users to interact with the assistant without accessing the underlying Python code.

After executing the application launch cell in the Colab notebook, Gradio generates a temporary public sharing link using `share=True`. This link allows users to access the running application through a web browser, even when they are not working directly inside the Colab notebook.

### Temporary Gradio Link Availability

The free Gradio public sharing link is temporary and is generally available for up to seven days under the current setup. It is not a permanent hosting address. Once the link expires, users will need to rerun the application in Google Colab and generate a new sharing link.

The availability of the link also depends on the Colab runtime remaining active and the application process continuing to run. Disconnecting or terminating the runtime will make the application inaccessible through that link.

**Important:** The seven-day period should be treated as the expected availability described for this setup, not a guaranteed uptime period. The Colab runtime may disconnect earlier.

## Further Deployment

For permanent or longer-term public access, CampusDesk AI can be deployed on a dedicated hosting platform such as [Hugging Face Spaces](https://huggingface.co/spaces), subject to the platform's available hardware, resource limits, and hosting requirements.

**GitHub Repository:** [https://github.com/irene2024hub/CampusDesk-AI](https://github.com/irene2024hub/CampusDesk-AI)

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

## Acknowledgements and References

We sincerely appreciate **Digital SkillUp Africa (DSA 2.0), hosted by Incubator Hub**, for providing us with the learning environment, resources, and opportunity to develop **CampusDesk AI**.

Our special appreciation goes to our tutors, **Bashirudeen Opeyemi** and **Flora Oladipupo**, for their time, dedication, guidance, and commitment to sharing their knowledge with us throughout the programme. Their teaching and support have contributed significantly to our learning, growth, and understanding of the concepts and technologies applied in this project.

We also extend our heartfelt appreciation to the entire **Incubator Hub organising team, management, and staff** for their hard work, coordination, encouragement, and commitment to making this learning experience possible.

Finally, we appreciate every member of **Group 6** for their contributions, collaboration, teamwork, and commitment to bringing CampusDesk AI to life. This project represents our collective effort and the knowledge gained throughout the DSA 2.0 programme.
We also appreciate our 2,176 fellow learners and course mates for the shared knowledge, encouragement, collaboration, and support throughout this DSA 2.0 journey. We celebrate everyone's growth and wish us all continued success.


## Others Project technical documentation:

- Hugging Face Transformers documentation: https://huggingface.co/docs/transformers
- Sentence Transformers documentation: https://www.sbert.net/
- Gradio documentation: https://www.gradio.app/docs
- scikit-learn documentation: https://scikit-learn.org/stable/

## Challenges Faced

During the development of CampusDesk AI, we encountered several challenges:

1. **Data Availability:** Sourcing and organising reliable student financial aid information.
2. **Language Understanding:** Handling differences between English and Nigerian Pidgin.
3. **Model Evaluation:** Comparing two classification approaches and selecting the most suitable model.
4. **Retrieval Accuracy:** Ensuring responses were relevant and grounded in available information.
5. **Computational Resources:** Managing model loading, processing requirements, and deployment limitations.
6. **System Integration:** Connecting and testing the different AI components to work together effectively.

## Recommendations

1. Expand and regularly update the knowledge base with verified university information.
2. Improve Nigerian Pidgin understanding through more diverse training examples.
3. Continue evaluating model performance and overall response accuracy.
4. Strengthen retrieval and safeguards against unsupported answers.
5. Optimise the application for faster responses and efficient resource usage.
6. Conduct more user testing and maintain the system regularly.

## Future Direction

Future improvements will focus on expanding the knowledge base, improving bilingual support, enhancing response accuracy, and making CampusDesk AI more accessible and reliable for students.




