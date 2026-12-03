# STEPWISE - Find the mistake. Fix the thinking.

STEPWISE is an intelligent maths tutor prototype for Class 10 students. It focuses on the student's own working: the system aims to identify the earliest step its mathematical checks can verify as incorrect, then guide the learner toward a correction rather than immediately presenting a complete solution.

The web interface is built with Streamlit. Gemma 4 runs locally through Ollama for handwriting understanding and optional language support, while domain-specific validators provide the mathematical checks. Students can review and edit an extracted transcription before analysis.

## What the prototype does

- Accepts notebook images in PNG, JPG, JPEG, or WEBP format, up to 8 MB.
- Extracts a question and numbered steps with Gemma 4 Vision through a local Ollama server.
- Shows the extracted text for student review and editing before diagnosis.
- Supports built-in examples and manually entered questions and working.
- Routes supported problems to topic-specific mathematical validators.
- Highlights the first error and treats later steps as downstream of it.
- Provides Quick learner and Needs more support tutoring modes.
- Accepts follow-up questions and corrected steps, which are checked by the relevant validator.

Handwriting recognition can misread mathematical notation. Review the extracted text before checking the work, particularly symbols such as `1` and `l`, `-` and `=`, or `x` and `×`.

## Topics covered

The ten included image samples cover these ten topic types: quadratic equations, arithmetic progressions, coordinate geometry, trigonometry, mensuration, statistics, probability, quadratic word problems, simultaneous-equation word problems, and polynomials. Linear equations are also supported by the code but are not represented in those ten image samples. The project has not been evaluated across the complete Class 10 syllabus or a broader handwriting dataset.

| Topic | Example checks |
|---|---|
| Linear equations | Whether successive equation steps preserve a solution |
| Quadratic equations and factorisation | Factorisation and related algebra steps |
| Polynomials | Zeroes and coefficient relationships |
| Arithmetic progressions | Formula substitution and term calculations |
| Coordinate geometry | Distance calculations and arithmetic |
| Trigonometry | Standard angles and values |
| Mensuration | Formula choice, volume or surface-area calculations, and units |
| Statistics | Frequency-weighted mean calculations |
| Probability | Favourable outcomes compared with total outcomes |
| Quadratic word problems | Translating and expanding given relationships |
| Simultaneous-equation word problems | Checking the setup and solution steps |

## How a session works

1. **Choose a problem.** Select a sample, upload a notebook photo, or enter the question and working manually.
2. **Read the attempt.** For an uploaded photo, use the Gemma 4 Vision action to extract the question and steps.
3. **Review the transcription.** Correct any misread symbols or missing steps before analysis.
4. **Check the working.** STEPWISE routes the problem to a supported validator. Gemma can suggest a topic and preliminary diagnosis when enabled, but the validator supplies the mathematical result.
5. **Work through a hint.** Use the selected learner mode, follow-up field, or simpler-example controls to explore the mistake.
6. **Try a correction.** Enter a replacement for the flagged step. STEPWISE checks it with the relevant validator.

## Approach

Gemma 4 (`gemma4:e2b`) is accessed through Ollama at `http://localhost:11434` by default. The model handles image-to-text extraction and can provide preliminary topic and diagnosis suggestions or natural-language tutor phrasing. The endpoint and model can be configured with `OLLAMA_BASE_URL` and `OLLAMA_MODEL`.

The model's proposed error location is not treated as mathematical proof. `core/reasoning.py` sends the attempt to `core/validators/`, whose supported domain checks determine the diagnosis. If a model proposal disagrees with a verified validator result, the validator remains authoritative.

The validators aim to locate the earliest incorrect or unsupported transition. Later steps may depend on an earlier error, so they are presented as downstream rather than as separate mistakes. A proposed correction is checked against the relevant problem rules.

The tutor offers two learner modes. Quick learner uses shorter prompts. Needs more support can respond to confusion with a simpler explanation, an analogous example, or a smaller conceptual check. The tutoring state and response policy are in `core/tutor.py`.

## Project layout

```text
.
├── app.py                         Streamlit interface and session flow
├── core/
│   ├── gemma_client.py            Local Ollama HTTP client
│   ├── image_understanding.py     Image preparation and Gemma Vision extraction
│   ├── ocr.py                     Image validation and preprocessing
│   ├── models.py                  Shared result and tutoring data structures
│   ├── reasoning.py               Model proposal and validator handoff
│   ├── tutor.py                   Hint policy and follow-up handling
│   └── validators/                Topic routing and deterministic checks
├── assets/
│   └── test_data/
│       ├── ground_truth.json      Ten sample problem definitions
│       ├── conversations/         Learner conversation fixtures
│       └── images/                Sample notebook images
├── scripts/
│   ├── evaluate_dataset.py        Image extraction and diagnosis runner
│   └── test_student_conversations.py  Tutoring-flow fixture runner
├── tests/                         Unit and Streamlit interface tests
├── outputs/                        Generated conversation reports and transcripts
├── requirements.txt               Python dependencies
└── .env.example                   Local Ollama configuration example
```

## Setup

### Requirements

- Windows, macOS, or Linux with Python 3.10 or later.
- Ollama installed locally for Gemma-backed image reading and language generation.
- Enough memory and disk space for the selected model. Performance depends on the machine.
- Internet access for initial Python package and Ollama model downloads. No paid API key is required.

### Install dependencies

In PowerShell, from the project directory:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

On macOS or Linux, activate the environment with `source .venv/bin/activate`, then run the same pip commands.

### Prepare Ollama

Install Ollama, ensure its local service is running, and download the configured model:

```powershell
ollama --version
ollama pull gemma4:e2b
```

The Ollama client reads `OLLAMA_BASE_URL` and `OLLAMA_MODEL` from `.env` in the project directory. Edit the copied `.env` file if your local endpoint or model differs. Values already set in the shell are also supported. The defaults are:

```dotenv
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=gemma4:e2b
```

## Run the app

From an activated environment:

```powershell
python -m streamlit run app.py
```

Streamlit prints the local address to open in a browser. On Windows, you can also launch it without activating the environment:

```powershell
.venv\Scripts\python.exe -m streamlit run app.py
```

## Test and evaluation commands

Run the project tests with:

```powershell
python -m pytest -v
```

Run all ten image cases or one selected case with:

```powershell
python scripts\evaluate_dataset.py --all
python scripts\evaluate_dataset.py --sample HW03
```

The image runner compares extracted questions and steps and the resulting diagnosis with `ground_truth.json`. To skip the optional Gemma text-reasoning proposal:

```powershell
python scripts\evaluate_dataset.py --sample HW03 --no-gemma-reasoning
```

Run the quick-learner and needs-more-support conversation fixtures with or without Gemma phrasing:

```powershell
python scripts\test_student_conversations.py --all
python scripts\test_student_conversations.py --all --no-gemma
python scripts\test_student_conversations.py --sample HW03 --no-gemma
```

Conversation summaries and transcripts are written under `outputs/conversations/`. The image runner writes its generated reports and predictions under `outputs/`; it does not use a separate evaluation subfolder.

## Sample data and recorded results

`assets/test_data/ground_truth.json` defines ten sample problems, `HW01` through `HW10`. Eight attempts have an expected first error, and two are intended to be fully correct. The quick-learner and needs-more-support conversation fixtures use these problem definitions.

The checked-in conversation report records **20 of 20 fixture runs passed**, with Gemma natural-language phrasing disabled. This result covers the conversation fixtures and validators; it does not measure handwriting recognition.

Testing has been limited to the ten included image samples and the topic types listed above. The sample manifest expects `.png` filenames, while the image files use the `.jpeg` extension, so the image runner will skip them until the manifest and filenames are aligned.

## Known limitations

- The image manifest names `HW01.png` through `HW10.png`, but the included files use `.jpeg` extensions.
- Handwriting recognition may misread mathematical notation; student review is required.
- The validators cover selected problem patterns, not every Class 10 question or solution method.
- Local model speed and feasible model size depend on the computer running Ollama.

## Source modules

- `app.py` builds the Streamlit interface, manages session state, and connects image upload, review, diagnosis, tutoring, and correction controls.
- `core/gemma_client.py` wraps Ollama's local chat and model-status endpoints.
- `core/ocr.py` validates uploaded images and prepares them for display and vision processing.
- `core/image_understanding.py` sends a prepared image to Gemma Vision and parses the question and steps.
- `core/reasoning.py` optionally requests a model proposal and delegates diagnosis to the validators.
- `core/tutor.py` manages learner mode, hint progression, follow-up actions, and correction dialogue.
- `core/models.py` contains the shared diagnosis, extraction, correction, and tutor-state structures.
- `core/validators/` contains the topic router, mathematical checks, and correction verification.
- `scripts/evaluate_dataset.py` compares extracted attempts and diagnoses with the sample ground truth.
- `scripts/test_student_conversations.py` runs the conversation fixtures for both learner modes.

## Acknowledgements

STEPWISE uses these open-source projects:

- [Ollama](https://ollama.com/) to run a local model server.
- [Gemma](https://ai.google.dev/gemma) (`gemma4:e2b`) for local vision and optional language-model capabilities.
- [Streamlit](https://streamlit.io/) for the web interface.
- [SymPy](https://www.sympy.org/) for symbolic mathematics.
- [Pillow](https://python-pillow.org/) for image handling.
- [Requests](https://requests.readthedocs.io/) for local Ollama HTTP calls.
- [python-dotenv](https://github.com/theskumar/python-dotenv) to load local Ollama settings from `.env`.

Each project remains the work of its respective authors and is distributed under its published license. STEPWISE's interface, validator logic, first-error flow, and tutoring policy are implemented in this project.

