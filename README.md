# AI Support Ticket Triage Tool

A Python portfolio project that automatically classifies, prioritises, and drafts first responses for IT support tickets — built to demonstrate skills relevant to an IT Support Analyst role.

---

## What It Does

The tool loads IT support tickets from a CSV file and runs them through two independent classification pipelines:

1. **Rule-based classifier** — matches keywords against a dictionary of IT terms and picks the highest-scoring category. Fully transparent: every decision can be traced to a keyword match.
2. **ML classifier** — converts ticket text to TF-IDF feature vectors and trains a Logistic Regression model on labelled sample data. More flexible, but requires labelled examples.

For each ticket the tool also:
- Assigns an **SLA target** (P1 = 1 hour → P4 = 3 business days)
- Checks **SLA compliance** against the ticket's creation timestamp
- **Drafts a first-response reply** by finding the most relevant knowledge base article (TF-IDF cosine similarity) and inserting a snippet into a polite template
- Optionally sends the ticket + KB extract to **Claude Haiku** to generate a natural-language reply (requires an API key; tool runs fully offline without one)

Results are shown in a **Streamlit web dashboard** with summary metrics, a category bar chart, a filterable ticket table, and a reply drafting panel.

---

## Tech Stack

| Layer | Technology |
|---|---|
| Language | Python 3.11 |
| ML / NLP | scikit-learn (TF-IDF, Logistic Regression, cross-validation) |
| Dashboard | Streamlit |
| CLI output | Rich |
| LLM (optional) | Anthropic Claude Haiku |
| Testing | pytest |
| Data | CSV (pandas for display) |

---

## Project Structure

```
ai-support-triage/
├── README.md
├── requirements.txt
├── .env.example              # Copy to .env and add your API key
├── conftest.py               # pytest path setup
├── main.py                   # CLI entry point
├── data/
│   └── tickets.csv           # 40 generated sample tickets
├── knowledge_base/           # Editable Markdown articles
│   ├── password_reset.md
│   ├── hardware_issues.md
│   ├── software_install.md
│   ├── network_vpn.md
│   ├── account_management.md
│   └── email_issues.md
├── src/
│   ├── generate_data.py      # Writes 40 sample tickets to data/tickets.csv
│   ├── data_loader.py        # Ticket dataclass + CSV loader
│   ├── classifier.py         # RuleBasedClassifier + MLClassifier
│   ├── sla.py                # SLA targets and compliance checking
│   ├── reply_generator.py    # KB matching + optional Claude API
│   └── dashboard.py          # Streamlit web app
└── tests/
    ├── test_classifier.py
    ├── test_sla.py
    └── test_reply_generator.py
```

---

## How to Run

### 1. Install dependencies

```bash
cd ai-support-triage
pip install -r requirements.txt
```

### 2. Generate sample ticket data

```bash
python main.py --generate
# → Generated 40 tickets → data/tickets.csv
```

### 3. Launch the Streamlit dashboard

```bash
streamlit run src/dashboard.py
```

A browser window opens at `http://localhost:8501`.  Use the sidebar to switch between the rule-based and ML classifiers, and to enable Claude reply drafting if you have an API key.

### 4. (Optional) Print a CLI report

```bash
python main.py --report
```

### 5. (Optional) Enable Claude reply drafting

```bash
cp .env.example .env
# Edit .env and add your ANTHROPIC_API_KEY
streamlit run src/dashboard.py
# Toggle "Use Claude for replies" in the sidebar
```

### 6. Run the tests

```bash
pytest tests/ -v
```

---

## Screenshot

*Add a screenshot of the Streamlit dashboard here once running.*

![Dashboard screenshot](screenshot.png)

---

## Accuracy Results

Both classifiers are evaluated against the ground-truth `category` labels in `tickets.csv`.  ML accuracy is measured using 5-fold stratified cross-validation.

| Classifier | Category Accuracy | Notes |
|---|---|---|
| Rule-based (keyword matching) | **82%** | Measured directly on 40 labelled samples |
| ML: TF-IDF + Logistic Regression | **48%** | 5-fold stratified CV on 40 labelled samples |

> **Why does the rule-based classifier win here?** Two reasons.  First, the keyword lists were written to match these specific sample tickets.  Second, the "Other" category has only 5 samples — with 5-fold CV that means each fold trains on just 4 examples and tests on 1, so the ML model almost never correctly learns that class.  This is a genuine small-data problem: in a real deployment with 500+ labelled tickets, ML accuracy typically surpasses rule-based by 10–20 percentage points.  The low ML number is worth explaining in an interview — it shows you understand *why* the number is what it is, not just what the number is.

---

## What I Learned / What I'd Improve

**What I learned:**
- **TF-IDF and cosine similarity** are practical, lightweight tools for text matching that don't require a large model or GPU — ideal in enterprise IT environments where compute is constrained.
- **Cross-validation on small datasets** is critical for honest accuracy reporting; a simple train/test split on 40 samples would give wildly variable results.
- **Graceful degradation design** — building the LLM step as a clearly isolated, optional feature means the tool is always useful even without an API key.
- **Streamlit** makes it possible to turn a script into a shareable, interactive demo in a few hundred lines, which is a strong CV differentiator.

**What I'd improve with more time:**
- **More training data** — collect real labelled tickets from a live helpdesk system; accuracy on both classifiers would improve significantly.
- **Business-hours SLA clock** — pause SLA timers outside working hours and bank holidays for accurate compliance reporting.
- **Helpdesk API integration** — connect directly to Jira Service Management or Zendesk via their REST APIs to auto-triage incoming tickets in real time.
- **Confidence threshold for ML** — if the ML model's prediction confidence is below ~60%, fall back to the rule-based classifier as a safety net.
- **Active learning loop** — when an agent overrides the predicted category, capture that correction and add it to the training set for the next model retraining cycle.
