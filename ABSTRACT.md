# freeassist: abstract

## The problem

Free support advisors handle live calls. During a call, they have to do three things quickly: follow a diagnostic procedure, find the right help article or standard response (*réponse type*) to copy, and trigger internal actions such as line checks, tickets or technician visits.

I built `freeassist`, a CLI copilot for these calls. The advisor types what the subscriber says, in French. After each message, the copilot shows a **call card**: what to ask next, what the systems show, a suggested answer, the conclusion, the actions to confirm and the texts to copy.

## The principle I kept throughout: the LLM interprets, the code decides

I gave the LLM only three narrow jobs:
1. **Routing.** Is the message about a diagnostic tree, a tool, or a knowledge question?
2. **Extraction.** Does "il a tout débranché, ça coupe toujours" answer the current question with yes, no or unknown?
3. **Writing.** Turn the retrieved sources into at most 5 French bullets, each citing its source.

Everything else is plain, tested Python: the tree navigation, the tool calls and their safety guard, the search, and the end-of-call summary.

The LLM returns one JSON object per turn, validated against a schema, and the code acts on it. This has three consequences I wanted:
- A tree or tool name the LLM invents is never executed. The code falls back to a knowledge-base search.
- A vague answer ("unknown") never moves the tree. The copilot asks the advisor to rephrase the question.
- If the LLM is down, the diagnosis goes on with `o`/`n`, which need no LLM.

## The data: what was provided, what I added

I did not modify the provided files. `prod_knowledge.sqlite3` and `diagnoses.json` are in the repository exactly as I received them, and the code opens the database read-only.

What I derived from them, without changing them:
- **A search index** (`index/`, rebuilt by `uv run freeassist index`, not committed). It is a cleaned copy of the database: fixed text, empty and duplicated standard responses left out, roaming pages turned into a price table.

What I added, each in its own file, and why:
- **`trees_overlay.json`.** The trees point to 6 standard responses (`SR_*`) that do not exist in the database, so a diagnosis could not show its response. I mapped each one to the closest real standard response. The file also states what yes and no mean for every question, because some questions are asked as "X or Y?". The code applies it on top of the trees when it loads them.
- **`data/subscribers.json`.** The tools in the trees (line checks, speed tests, billing status) need a subscriber's data, and I have no access to Free's back-office. So I wrote 5 fictional subscribers, each built to lead to a different branch of a tree, and the tools are mocks that read them. The brief allows mock data and services. The values and thresholds are illustrative, not Free's.
- **`eval/retrieval_queries.jsonl` and `eval/scenarios.jsonl`.** No test data came with the brief, and I wanted to measure my choices instead of guessing. I wrote 33 questions with their expected document, and 100 scripted calls.

**Everything I measured runs on this simulated setup.** Each of the 100 scenarios loads one of the 5 fictional subscribers, and the tools return mock data. The scores therefore measure how well the copilot understands the advisor, follows the trees and finds the right documents. They say nothing about real back-office systems. The 79 unit tests go one step further: they replace the LLM and the embedding model with fakes, so they check the code's logic and need no model at all.

## How I built each part

| Part | What I did | What I rejected, and why |
|---|---|---|
| Knowledge base | I clean the provided database into a local index: 1,055 articles and 468 standard responses (I dropped the empty and duplicated ones). I parse the 246 roaming pages into a table, served by a `roaming_tariff(country)` tool. | Indexing the roaming pages as text: 246 near-identical pages drown the search, and prices must be exact, not paraphrased. |
| Search | Hybrid search: SQLite FTS5 BM25 for exact tokens (error codes, RT numbers, box names) and a small multilingual embedder (`multilingual-e5-small`, on CPU) for paraphrases, fused with Reciprocal Rank Fusion. Articles and standard responses are ranked separately. The subscriber's Freebox model gets a small boost, and an exact RT number is pinned first. | A vector database: overkill for 1,500 documents. A cross-encoder reranker: I measured it (see below), and it stays optional and off. |
| Diagnostic trees | I run the 3 provided trees unchanged, validated by pydantic (every link resolves, no cycles), in a small state machine that only accepts yes or no. A small overlay maps the 6 `SR_*` references, which do not exist in the database, to real standard responses, and states what yes and no mean for every question. When a question appears, its read-only checks run automatically, and the copilot suggests an answer when the evidence points one way. | Letting the LLM walk the tree freely: not auditable, and it can skip steps. |
| Tools | 18 mock tools: the 13 of the trees, plus `ping_freebox`, `refresh_config`, `schedule_technician`, `roaming_tariff` and `check_line_status`. They read 5 fictional subscribers I wrote. Actions with side effects (`open_ticket`, `schedule_technician`, `refresh_config`) wait for an explicit `y/N`. | Letting the LLM trigger actions directly. |
| LLM | One OpenAI-compatible client (`LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL`), so the same code runs on a self-hosted vLLM model or a hosted API. The decision uses a strict JSON schema enforced by the server; answers are streamed. Outside a diagnosis, the router also sees the last 2 turns, so a follow-up like "et en Corée du Sud ?" is understood. | Native tool calling: its support varies across open-weights models and vLLM parsers. Agent frameworks: more code to explain, no gain here. |
| Call card | A `rich` card with French labels, always in the same order. `o`/`n` answers skip the LLM. After a free-text answer, a `COMPRIS` line shows how the LLM read it, and `/back` undoes one step. `/summary` writes a CRM note from facts only, never from the LLM. Each turn is logged as one JSON line with its latencies. | A free chat transcript: harder to scan during a call. |

## What I measured

**Search.** I wrote 33 queries with their expected document (`uv run freeassist eval retrieval`): 10 contain an exact token (an error code, an RT number, a box name), and 23 are paraphrases that share few words with the document. For each query, I look at the rank of the expected document:
- **R@1**: the share of queries where it comes first;
- **R@5**: the share where it is in the top 5;
- **MRR@10**: the average of 1/rank (1 when first, 0.5 when second, 0 when not in the top 10);
- **R@5 exact** and **R@5 paraphrase**: R@5 on each of the two groups.

| Configuration | R@1 | R@5 | MRR@10 | R@5 exact | R@5 paraphrase |
|---|---|---|---|---|---|
| BM25 | 0.55 | 0.67 | 0.61 | 0.90 | 0.57 |
| Dense | 0.58 | 0.82 | 0.67 | 0.90 | 0.78 |
| Hybrid | 0.55 | 0.76 | 0.63 | 1.00 | 0.65 |
| **Hybrid + tag boost (default)** | **0.61** | 0.76 | **0.67** | **1.00** | 0.65 |

I kept hybrid + tag boost: it has the best top-1 and never misses an exact token such as an error code or an RT number. Dense search is better on paraphrases. In the copilot, I search with both the LLM's rewrite of the question and the advisor's own words, and fuse the two rankings: this fixed a miss I found in the scenarios.

**End to end.** I wrote 100 scripted calls (`uv run freeassist eval scenarios`), covering the 3 trees and their 12 conclusions, knowledge questions, tools and follow-ups, in three sets:
- **15 development scenarios**, which I used to find and fix bugs;
- **35 held-out scenarios**, written after the last prompt change of that phase and never used for tuning. Their score is the honest one;
- **50 hard scenarios**, written after manual testing showed me that the first two sets were too close to the wording of the trees and article titles. They use subscriber wording, indirect answers and follow-ups. They aim at known weaknesses on purpose: a stress test, not an average.

A scenario is a short call, written as one line of JSON. Each turn gives what the advisor types and what should happen. For example, `fixed_provider`, with the subscriber `FBX-0001`:

| The advisor types | Expected |
|---|---|
| "client en ADSL, ça décroche plusieurs fois par soir et le débit s'effondre" | the fixed-line tree starts |
| "effectivement les compteurs montrent plein de resynchros" | read as yes |
| "il a branché la box direct sur la prise principale sans rallonge, aucun changement, ça coupe toujours" | read as no; conclusion "provider issue"; `open_ticket` proposed |

The answers are written in free text, never as a plain "oui" or "non", so every scenario really tests how the LLM reads the advisor. Each scenario starts by loading its subscriber again, so nothing carries over from the previous one.

Each turn is graded with the checks that apply to it:
- **Routing**: the right tree started, the right tool ran or was proposed, or a knowledge answer was given;
- **Yes/no extraction**: the tree moved with the expected answer (if it did not move, the answer counts as "unknown");
- **Conclusion**: the right conclusion was reached, with the expected action proposed;
- **Gold retrieved**: for a knowledge question, the expected document is among the 5 sources shown to the LLM;
- **Valid citations**: every `[source]` cited in the answer is one of those 5 sources. An answer that says "Aucune procédure trouvée" also counts as valid, since refusing is correct when nothing fits.

A scenario passes only if all its checks pass. I grade what the advisor would see on the card, not the raw LLM output, so the safety nets in the code count too: for example, an invented tree name that the code turns into a knowledge search.

**Choosing the model.** I ran two models on the first 50 scenarios, each on one RTX 3090 with vLLM, with the same code and server options:

| Model | Held-out | All 50 | Routing | Yes/no extraction | Conclusion | Valid citations | Decision p50 | First token p50 |
|---|---|---|---|---|---|---|---|---|
| **Mistral-Small-3.2-24B (AWQ 4-bit)** | **32/35** | **47/50** | **51/52** | **59/61** | **26/26** | **10/11** | 1.8 s | 1.1 s |
| Qwen3-8B (BF16, no thinking) | 27/35 | 40/50 | 46/52 | 57/61 | 23/26 | 9/11 | 1.7 s | 0.4 s |

I chose Mistral. Its lead (32/35 against 27/35) comes from one run, so it is suggestive rather than proven, but the kind of errors decided it: Qwen twice read an answer about a working Ethernet connection as yes, which sends the diagnosis down the wrong branch, and it cited a source that does not exist. The advisor cannot easily spot such errors. A slower first word is visible and harmless.

The development runs revealed 5 real issues. I fixed each with a general rule, never with a scenario's wording:
- **Runaway JSON.** With a schema enforced, the server let the model emit whitespace until a timeout (up to 17 s). vLLM's `disable_any_whitespace` option fixed it.
- **Search rewrite.** The LLM's rewrite of a question lost the right article. I now fuse it with the raw words.
- **Wrong intent.** The model sometimes "answered" a question while no diagnosis was running. The code now starts the named tree.
- **Missing state.** When no diagnosis was running, the prompt said nothing about it, and Qwen answered a question that did not exist. Stating it explicitly took Qwen from 9/15 to 13/15 on the development set.
- **Roaming.** Roaming questions went to the knowledge base, which has no roaming pages. The prompt now says that prices come only from the tool.

**What I tried on the hard set.** I took three ideas from public RAG projects and measured each on the 100 scenarios:

| Setup | Dev | Held-out | Hard | All | Extraction | Gold retrieved |
|---|---|---|---|---|---|---|
| Baseline | 15/15 | 32/35 | 34/50 | 81/100 | 84/89 | 18/33 |
| + routing rule for how-to questions + 2-turn history everywhere | 13/15 | 26/35 | 33/50 | 72/100 | 79/89 | 20/33 |
| same + cross-encoder reranker | 12/15 | 27/35 | 34/50 | 73/100 | 79/89 | 21/33 |
| History outside a diagnosis only | 15/15 | 33/35 | 35/50 | 83/100 | 86/89 | 19/33 |
| **Final: same + yes/no labels on every question** | **15/15** | **32/35** | **36/50** | **83/100** | **87/89** | **20/33** |

- **The routing rule was a regression.** All 8 roaming requests became knowledge questions. I removed it. I had changed three things at once, and the held-out and hard sets caught what I would otherwise have shipped.
- **History inside a diagnosis hurt yes/no extraction**: 3 billing answers flipped. There, the current question is the only useful context, so I send the history only outside a diagnosis.
- **The reranker** (`bge-reranker-v2-m3-int8`) raised R@1 from 0.61 to 0.67 offline, but lowered R@5 on exact tokens from 1.00 to 0.90 and cost 1.1 s per question on CPU. End to end, it fixed one scenario and broke two. I left it optional and off.
- **The +2 over the baseline is noise-level.** One held-out scenario with identical prompts flipped between runs: vLLM is not bit-exact at temperature 0. I read it as "no regression, small gain on follow-ups".
- **The yes/no labels came from testing the copilot by hand.** As an advisor, I typed "chez ses parents ça marche nickel", and it was read as yes on "is the problem reproducible elsewhere?". I first also added that sentence as an example in the prompt; the eval showed a neighbouring scenario flipping, so I removed the example and kept the labels. Since the LLM will always misread some answers, I also added the `COMPRIS` line and `/back`, so that every misread is visible and cheap to undo.
- **Latency** of the final setup on one RTX 3090: decision p50 1.5 s, first answer token 0.9 s.

**What still fails** (17 scenarios out of 100):
- retrieval: the right article is not in the top 3 (6), for example "il part chez SFR, il doit rendre la box ?";
- an information request routed to a tree or a tool (6), for example a TV problem, for which no tree exists;
- a follow-up whose search lacks the topic of the previous question (1);
- yes/no extraction (2), and a city the tariff tool does not know ("Londres"), and one answer without a citation.

## Problems I met in the data and in real use, and how I solved them

Besides the model and prompt issues above, these are the problems that real data and real advisor messages caused:

| Problem | Example | What I did |
|---|---|---|
| Punctuation broke the keyword search | In a raw SQLite FTS5 query, `88:88` is read as a column name, and `,` `?` `-` are syntax errors, so "clé wifi ?" or "wi-fi" would crash the search | I turn every question into quoted words joined by `OR`, so punctuation never reaches the query syntax. |
| French word forms did not match | "prélevée" did not find "prélèvement", and FTS5 has no French stemmer | Words longer than 6 letters are searched as a prefix (`"prélev"*`): keyword recall@5 went from 0.61 to 0.67. |
| Missing accents | Advisors type "debit" for "débit" | The index ignores accents (`remove_diacritics`). |
| An RT number was not found first | "RT245" is an identifier, but embedding noise outvoted the exact keyword match | An exact RT number is pinned first. |
| Standard responses matched badly by meaning | An RT body is the reply sent to the subscriber, not a description of the problem | I embed the RT title and the start of its body. |
| The embedding model needs prefixes | `multilingual-e5` was trained with `query:` and `passage:` | I add them; without them, quality drops. |
| Dirty article text | `&lt;` entities, words glued by HTML stripping (`FreeboxVotre`), steps flattened on one line, non-breaking spaces | A cleaning pass before indexing: unescape, split glued words (with a whitelist for real names such as `FreePlugs` or `iPhone`), one line per `Étape N`, normal spaces. |
| Empty and duplicated standard responses | Copies in the source table | Dropped at indexing time. |
| Emoji in standard-response titles crashed the CLI on Windows | The Windows console is not UTF-8 by default | The CLI forces UTF-8 output. |
| Text in brackets could be read as formatting | The terminal library treats `[...]` as style codes | All data is printed as plain text objects. |
| Standard responses with blanks to fill | 56 of them contain `XXXX` (a date, an amount) | The blanks are highlighted, so the advisor fills them before sending. |
| The trees reference 6 standard responses that do not exist | `SR_FIXED_WIFI_OPTIMIZATION` is not in the database | I mapped each one to the closest real response, in an overlay file; the provided files stay untouched, and a test checks every mapping. |
| Questions asked as "X or Y?" in a yes/no tree | "Is the rejection confirmed by the bank, or is it a display delay?" | Each branch says what yes and no mean, for the advisor and for the LLM. I later did it for every question. |
| Roaming prices buried in 246 near-identical pages | One page per country, three plans each | Parsed into a table served by a tool, so prices are exact. |
| A tool that does not apply to the subscriber | A line check for a mobile-only subscriber | The tool returns a readable error; the call never crashes. |
| A ticket requested without a category | "ouvre un ticket pour elle" crashed `open_ticket` | Found by testing by hand; the category now has a default. |
| The LLM server is down or times out | Network or GPU issue during a call | The card says so, and the diagnosis goes on with `o`/`n`, which need no LLM. |

## Why I did not fine-tune

I kept the knowledge in the documents, not in model weights. The copilot must give exact procedures and prices, with a source the advisor can check. A model fine-tuned on the articles would remember them only approximately, could not cite them, and would need retraining whenever Free changes an article; rebuilding my index takes about 45 s. Above all, none of the failures I measured was a knowledge failure: they were a decoding bug, missing state in the prompt, rankings, routing and misread answers. I would fine-tune only a targeted behaviour, and only if it beats the current setup on the same evaluation.

## Limitations

- **The evaluation is small.** 33 queries and 100 scenarios, one run each, no confidence intervals: a difference of 1 or 2 scenarios is noise. I wrote the scenarios and the prompts myself; the held-out set limits that bias but does not remove it.
- **I check citations, not faithfulness.** I verify that every cited source was given to the model, not that the sentence says what the source says.
- **The answer does not refuse enough.** When the search misses, the LLM often builds bullets from off-topic sources instead of saying "Aucune procédure trouvée". I saw it on "Bonjour", a lost phone and a termination request.
- **No clarifying question, no "none of the trees".** A vague or out-of-scope message is routed to the closest-looking option. The fixed-line tree can even start for a mobile-only subscriber; the tools then report that there is no fixed line, but the copilot does not warn.
- **Paraphrases.** About 1 paraphrased question in 3 misses its document in the top 5.
- **The back-office is simulated.** Tools and subscribers are fictional, tickets live in memory, and there is a single advisor session.

## What I would do next

1. **A larger evaluation**: a few hundred scenarios, partly sampled from real anonymised advisor notes, several runs per model, confidence intervals.
2. **Better retrieval on paraphrases**: fine-tune the embedder on question-article pairs (one GPU, about an hour), since the misses are vocabulary gaps ("l'empêcher de l'appeler" against "bloquer un numéro"); run the reranker on GPU.
3. **Faithfulness and relevance checks**: ask the model to quote its source word for word and check the quote in code; grade the sources before answering, and say so when none is relevant.
4. **Two missing intents**: "none of the trees matches" and "ask the advisor a clarifying question".
5. **Targeted fine-tuning, if measured worthwhile**: a LoRA adapter on an 8B model for routing and extraction, to get 24B accuracy at 8B latency.
6. **Production**: real back-office APIs behind the same tool interface, audit logs of every confirmed action, personal data masked before any hosted LLM, monitoring from the JSON logs.
