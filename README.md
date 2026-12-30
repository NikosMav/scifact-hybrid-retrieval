# Before and after reading

Does a small AI model judge scientific claims better after reading the research? I asked it twice: once from memory, and once with three research abstracts in front of it. Then I compared both answers with expert labels.

The result is a small RAG chat that runs on a laptop, built with LangChain, Gradio and Qwen3-4B alongside NVIDIA's course *Building RAG Agents with LLMs*.

| 188 claims with an expert label | Matched the experts |
| --- | ---: |
| From memory | 87 (46%) |
| **After reading three abstracts** | **142 (76%)** |
| Always answering "supported" | 124 (66%) |

Reading fixed 66 answers and broke 11. The gain is 29 percentage points before rounding (95% interval 21 to 37). "Cannot tell" counts as a miss.

**[Read four recorded conversations](https://nikosmav.github.io/scifact-hybrid-retrieval/)**, including the failures.

![A chat where the model answers a claim from memory, then again after reading three abstracts](docs/before-after.png)

## How it works

1. **Ask.** You type a scientific claim. The model answers from memory.
2. **Search.** Keyword search and meaning-based search each rank 5,183 abstracts. The two rankings are combined, and the best three are kept.
3. **Read.** The model answers again and quotes the sentences it cites. Code checks that every quote is a real sentence from those abstracts.
4. **Follow up.** You ask more questions about the same abstracts.

A real quote does not prove the answer, and this is **not a fact-checker**. [How the comparison works, and what it does not show](docs/before-after.md).

## Finding the right papers

The model can only read what the search finds, so I measured the search separately.

| Search method | Ranking score (nDCG@10) |
| --- | ---: |
| Keywords (BM25) | 0.68 |
| Meaning (MiniLM) | 0.65 |
| **Both combined** | **0.72** |

The chat uses the combined search. In the 188 claims above, it put a paper with the expert evidence in the top three for 167.

I compared the search methods on the same 300 SciFact claims that the reading test draws from, with different search settings. So this is not a test on unseen claims, and it does not show that better search caused the gain from reading. [Full search results and failures](docs/search.md).

## From the course to this project

NVIDIA's course ends with a chatbot that answers questions about research papers, graded by an LLM. This project uses the same building blocks and asks what the reading is worth:

- **Same:** LangChain pipelines, embedding search, a chat that remembers the conversation, and a Gradio interface.
- **Added:** keyword search next to embedding search, an answer from memory to compare with, and labels from expert annotators instead of an LLM as the judge.
- **Left out:** a vector database. The embeddings of all 5,183 abstracts take about 8 MB, so searching every one is fast enough.

## Run it on your computer

You need Python 3.11, 3.12 or 3.13 and a graphics card with 4 GB of memory. No account or API key is needed.

```bash
git clone https://github.com/NikosMav/scifact-hybrid-retrieval
cd scifact-hybrid-retrieval
python -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -e ".[chat]"
python scripts/download_scifact.py data/scifact
```

Download [llama.cpp](https://github.com/ggml-org/llama.cpp/releases) and the model file [`Qwen3-4B-Instruct-2507-Q4_K_M.gguf`](https://huggingface.co/unsloth/Qwen3-4B-Instruct-2507-GGUF) into one folder. Start the model there:

```bash
./llama-server -m Qwen3-4B-Instruct-2507-Q4_K_M.gguf -c 4096 -ngl 99 --parallel 1 --cache-ram 0 --port 8080
```

Leave it running. In a second terminal, go to this repository, activate `.venv` again and start the chat:

```bash
python -m evidence_retrieval.chat --data-dir data/scifact
```

The first start takes a few minutes because it prepares the search data. `--cache-ram 0` stops the server from filling your memory with old prompts.

## Check the numbers

```bash
python scripts/score_before_after.py results/before_after/answers.jsonl --data data/scifact
```

This rebuilds the reading results from the [saved answers](results/before_after/) without a model. It needs the SciFact download from the steps above. The rules were committed before the run. The claims have been public since 2020, so the model may have seen them. Similar comparisons exist, including [one on SciFact](https://github.com/frankgoldfire-sys/scifact-rag-eval).

To run the tests, install `python -m pip install -e ".[dev]"` and run `pytest`. They need no model or download.

## More

- [Results and the scripts that produce them](results/README.md)
- [Evidence reader](docs/reader.md): an earlier experiment that picks one useful sentence without a language model
- [Related research](docs/related-work.md)

Code is under the [MIT license](LICENSE.md). Claims, labels and abstracts come from [SciFact](https://github.com/allenai/scifact) and keep their own terms.
