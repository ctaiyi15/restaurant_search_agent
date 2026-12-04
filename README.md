# Restaurant Agent

A LangGraph agent for restaurant recommendations, searches, dish discovery, comparisons, and information checks. Uses OpenAI, Google Places, and web search to collect information, filter candidates, and generate answers.

## Setup and run

Install dependencies with `pip install -r requirements.txt`, then create a `.env` file:

```dotenv
LLM_API_KEY=your-openai-api-key
LLM_MODEL_ID=your-model-id
GOOGLE_API_KEY=your-google-api-key
DEFAULT_LOCATION=your-default-location
```

```powershell
python main.py "Find Chinese restaurants in Seattle rated at least 4.5."
```

## Testing and evaluation

Run a case from `intent_test_cases.txt`:

```powershell
python main.py --test-id REC01
```

Results are saved under `outputs/<TEST_ID>/`:
- `clean.txt`: final answer and node sequence.
- `full.txt`: detailed execution records.
- `evaluation.txt`: parsing checks, tool sequence, elapsed time, and token usage.


## Workflow

![Restaurant agent workflow](workflow.png)
