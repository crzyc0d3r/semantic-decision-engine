# semantic-decision-engine

A decision engine that answers classification-style questions in **one forward
pass**, by reading a handful of logits instead of generating text.

## Why

A surprising share of LLM calls in production are not asking the model to write
anything. They ask it to *pick*: which team owns this ticket, is this tool call
destructive, is this retrieved passage relevant, should this expense go to a
human. In all of those the set of valid answers is already known to the
application before the model runs.

Answering them by generating tokens is a poor fit:

- the model emits a sequence you then have to parse,
- the parse can fail, so you need retries,
- you pay for output tokens to recover information you already had,
- and the result is a string, with no usable notion of how close the call was.

This project takes the other path. Build a prompt that ends at `Label:`, run a
single forward pass, and look only at the logits for the tokens that stand for
your options. Softmax across *just those* and you get a probability
distribution over exactly the answers you allowed.

```
logits at the next position:   A: 8.2   B: 5.5   C: 4.8   (every other token ignored)
restricted softmax:            A: 0.91  B: 0.06  C: 0.03
```

No parsing, no retries, no output tokens, and a distribution rather than a
single guess — which is what lets you route low-margin cases to a human.

### The single-token rule

The trick only works if each option is addressable by exactly one token. A label
like `"technical support"` spans several, so options are addressed by single
capital letters and the real wording lives in the prompt beside each letter:

```
A = billing questions and payment problems
B = product errors and technical failures
C = login, password, and account access problems
```

The letters carry no meaning; they are handles for reading one logit each.
`sdengine/labels.py` proves each letter is one token on the loaded model before
any scoring happens — and it checks the space-prefixed variant too, because for
most tokenizers `"A"` and `" A"` are different tokens.

### The trap to know about

A restricted softmax always sums to one. Feed it a state that matches none of
the options and it will still hand back a confident-looking answer, because it
has nowhere else to put the mass. Every question should carry an `other` or
`escalate` option; the engine emits a warning when one is missing.

For the same reason, confidence here is the **margin between the top two
options**, not the top probability. `0.52` looks decisive until you notice the
`0.46` sitting behind it.

## Architecture

```mermaid
flowchart TD
    subgraph app["Your application"]
        S["State<br/>(text or JSON)"]
        Q["Questions<br/>Choice · Scale · Boolean"]
    end

    S --> R[DecisionRequest]
    Q --> R
    R --> E["DecisionEngine.decide()<br/>questions run concurrently"]

    E --> P["schema.render()<br/>prompt ending at 'Label:'"]
    E --> L["labels.plan_labels()<br/>letter → token id<br/>single-token check"]

    P --> C["ScoringClient"]
    L --> C

    subgraph server["SGLang server :30000"]
        TK["/tokenize"]
        SC["/v1/score<br/>one forward pass<br/>softmax over label_token_ids"]
    end

    L -.->|validate once| TK
    C --> SC
    SC -->|"scores [0.68, 0.31, 0.01]"| A

    A["Answer<br/>choice · probabilities<br/>confidence = p1 − p2"] --> G{"confidence ≥ threshold?"}
    G -->|yes| AUTO[Automated branch]
    G -->|no| HUMAN[Human review]

    A -.->|labelled outcomes| CAL["calibration_table()<br/>accuracy vs confidence<br/>→ sets the threshold"]
    CAL -.-> G
```

The comparison the benchmark runs:

```mermaid
sequenceDiagram
    participant B as benchmark.run
    participant W1 as scoring lane
    participant W2 as generation lane
    participant S as SGLang server

    B->>W1: start, wait at barrier
    B->>W2: start, wait at barrier
    Note over W1,W2: released together, so both<br/>lanes see the same load
    loop 100 cases
        W1->>S: POST /v1/score (1 forward pass)
        S-->>W1: probabilities over options
        W2->>S: POST /v1/chat/completions (up to 32 tokens)
        S-->>W2: free text → parse → label (or retry)
    end
    W1-->>B: latency, accuracy, calibration
    W2-->>B: latency, accuracy, unparsable count
```

## Code map

| Path | Responsibility |
|---|---|
| `sdengine/schema.py` | The question primitives — `Choice`, `Scale`, `Boolean` — and `DecisionRequest`. Owns prompt rendering, including the letter↔option mapping and the `Label:` ending. Validates option counts and uniqueness. |
| `sdengine/client.py` | The only module that knows an HTTP server exists. Wraps `/tokenize`, `/v1/score` and `/v1/chat/completions` over the standard library. Turns connection failures into one clear error. |
| `sdengine/labels.py` | Resolves each option letter to a token id and refuses anything that is not a single token. Handles the bare vs space-prefixed variants. Produces a `LabelPlan` that maps scores back onto option names. |
| `sdengine/engine.py` | Ties the three together. Runs a request's questions concurrently, computes the margin-based confidence and the expected value for ordered scales, warns about a missing escape hatch, and provides `calibration_table()` for threshold-setting and `as_dict()` for replay logs. |
| `decide.py` | The smallest end-to-end example: one ticket, one question, one forward pass. Start here. |
| `datasets/build.py` | Generates three balanced 100-case labelled datasets (support routing, candidate screening, expense review). Synthetic by design — the benchmark compares two paths on identical inputs, it does not claim a task accuracy figure. |
| `benchmark/questions.py` | One question per dataset, shared by both lanes so the task really is identical. |
| `benchmark/run.py` | Releases both lanes from a `threading.Barrier` against one server, times each case, parses the generation lane's text back into labels, and reports accuracy, p50/p95 latency and the unparsable count. |
| `tests/` | Runs with a stubbed client, so no GPU or server is needed: prompt shape, label resolution and its failure modes, restricted-softmax bookkeeping, margin-vs-maximum confidence, calibration binning, and the generation-lane parser. |

How the pieces fit: `schema` decides *what is asked*, `labels` decides *what is
read*, `client` performs the read, `engine` turns the read into a decision with
a confidence you can gate on. Each layer is replaceable — pointing `client` at a
different scoring backend is the only change needed to move off SGLang.

## Running it

**1. Start a server.** The scoring endpoint is what does the work.

```bash
pip install "sglang[all]>=0.4.6"
python -m sglang.launch_server \
  --model-path Qwen/Qwen2.5-0.5B-Instruct \
  --host 127.0.0.1 --port 30000
```

The first run downloads the checkpoint from Hugging Face. The 0.5B model is
enough for the walkthrough; `Qwen/Qwen3-4B-Instruct-2507` is a better default
for the benchmark.

**2. Run one decision** (second terminal):

```bash
pip install -r requirements.txt
python decide.py --show-prompt
```

```json
{
  "choice": "billing",
  "probabilities": {"billing": 0.68, "technical support": 0.31, "account access": 0.0, "other": 0.01},
  "confidence": 0.37
}
```

**3. Compare the two lanes:**

```bash
python datasets/build.py
python -m benchmark.run --dataset support_routing --model Qwen/Qwen3-4B-Instruct-2507
```

**4. Tests** (no server required):

```bash
python -m pytest tests -q
```

## Using it in an agent

```python
from sdengine import Choice, DecisionEngine, ScoringClient

risk = Choice(
    name="risk",
    prompt="Classify the risk of executing this tool call.",
    options=("read-only", "reversible", "destructive", "escalate"),
    descriptions={
        "read-only": "reads data and changes nothing",
        "reversible": "writes data but can be undone",
        "destructive": "deletes data or is otherwise irreversible",
        "escalate": "cannot be classified from the information given",
    },
)

engine = DecisionEngine(ScoringClient(model="Qwen/Qwen3-4B-Instruct-2507"))
answer = engine.ask(tool_call_json, risk)

if answer.choice == "read-only" and answer.accept(0.4):
    run(tool_call)
else:
    ask_human(tool_call, answer.probabilities)
```

That threshold of `0.4` is a placeholder. Derive your own: run the decision in
shadow mode against real traffic, feed the `(answer, ground truth)` pairs to
`calibration_table()`, and read the cut-off off the accuracy-vs-confidence
curve. A model whose accuracy does not rise with confidence is telling you the
decision is not ready to automate.

## What this approach cannot do

- **Write anything.** No summaries, no explanations, no reasoning traces.
- **Arithmetic, counting, dates, exact strings.** Do those in code.
- **Extract unknown values.** It ranks a list you supply; it cannot find
  candidates. Retrieve or extract first, then let it choose.
- **Multi-hop decisions.** Split them into separate questions, or use a
  reasoning model.

It also degrades with irrelevant context: everything in the prompt competes for
the same forward pass, so trim the state to what the decision needs.

## Upstream

- [SGLang](https://github.com/sgl-project/sglang) — serving runtime; the
  `/v1/score` endpoint is what makes the restricted softmax a single request.
- [Qwen](https://github.com/QwenLM/Qwen3) — the checkpoints used throughout.
