# EXPLAINED: how this project works and why it is built this way

This is the teaching companion to the [README](README.md). It explains the ideas behind each
piece, so that you could rebuild the project yourself, defend each decision in an interview, and
spot where it would break.

- [1. Fine-tuning vs RAG vs prompting](#1-fine-tuning-vs-rag-vs-prompting)
- [2. LoRA in one page](#2-lora-in-one-page)
- [3. Chat templates and loss masking](#3-chat-templates-and-loss-masking)
- [4. Why a mechanical evaluation beats an LLM judge here](#4-why-a-mechanical-evaluation-beats-an-llm-judge-here)
- [5. Overfitting to templates, and how the held-out set catches it](#5-overfitting-to-templates-and-how-the-held-out-set-catches-it)
- [6. Quantisation for serving](#6-quantisation-for-serving)
- [7. File tour](#7-file-tour)
- [8. Ten interview questions, with answers](#8-ten-interview-questions-with-answers)

---

## 1. Fine-tuning vs RAG vs prompting

Three ways to make a general model good at one job:

| | Prompting (zero/few-shot) | RAG | Fine-tuning |
|---|---|---|---|
| What changes | the input | the input (retrieved text is pasted in) | the **weights** |
| Good at | steering a capable model | injecting *facts* that change or are private | teaching a *behaviour*, *format* or *style* |
| Cost at inference | longer prompts | retrieval + longer prompts | none extra |
| Cost up front | none | an index | data + training |

Turning "a Deployment called web with 3 replicas" into YAML is a **behaviour** problem, not a
knowledge problem. The base model already knows what a Deployment is; what it lacks is
*discipline*: answer with YAML only, use current API versions (`autoscaling/v2`, not the removed
`v2beta2`), copy every requested value exactly, write env values as strings, don't invent
`initContainers` nobody asked for. There is no document to retrieve that fixes this, so RAG is the
wrong tool. Few-shot prompting helps (it is one of the baselines), but costs prompt tokens on
every call and still leaves the model free to drift. Fine-tuning moves the behaviour into the
weights.

When would RAG be right? If requests referred to *your* organisation's conventions ("use our
standard sidecar") that change over time, you would retrieve those conventions at request time
and keep the fine-tune for the output format. The two combine well.

## 2. LoRA in one page

A transformer is mostly large weight matrices `W` (here, for example, the 1536×1536 query projection
and the 1536×8960 MLP projections, in each of 28 layers). Full fine-tuning updates all 1.5 billion numbers.
LoRA (Hu et al., 2021) freezes `W` and learns a low-rank *correction*:

```
y = W x + (α / r) · B A x        A: r × d_in,  B: d_out × r,  r ≪ d
```

`B` starts at zero, so training starts from exactly the base model. With rank `r = 8`, a
1536×8960 matrix (13.8 M numbers) gets a correction with 8 × (1536 + 8960) = 84 k numbers. Across
every linear layer in all 28 blocks that is about 9.2 M trainable parameters, roughly 0.6 % of the
model (the exact figure printed by the training run is in the README). Benefits: optimiser state
is tiny, the adapter file is tens of MB, and the base model is shared between adapters.

MLX-LM's `scale` parameter plays the role of `α / r` directly (it multiplies `B A x`); this
project uses the library default of 20.

The owner's from-scratch implementation of LoRA and QLoRA (NF4 quantisation, double
quantisation), with the maths worked through, is at
[Developer1010x/lora-qlora-from-scratch](https://github.com/Developer1010x/lora-qlora-from-scratch).
That repository builds the mechanism; this one applies it to a real task with a real evaluation.

**Fusing.** After training, `W' = W + (α/r) B A` can be computed once and saved
(`mlx_lm.fuse`). The fused model is an ordinary checkpoint with no adapter overhead, which is
what any serving stack (here Ollama) needs.

## 3. Chat templates and loss masking

An instruct model is trained on conversations serialised in a fixed text format. Qwen2.5 uses
ChatML:

```
<|im_start|>system
You are a Kubernetes manifest generator. ...<|im_end|>
<|im_start|>user
Create a Deployment named web ...<|im_end|>
<|im_start|>assistant
apiVersion: apps/v1
kind: Deployment
...<|im_end|>
```

Two consequences:

1. **Train and serve with the same template.** The training data is stored as `messages`
   (MLX-LM's `chat` format) and rendered by the tokenizer's own template, and the evaluation
   renders prompts through the same `apply_chat_template` call. The Ollama `Modelfile` writes
   the ChatML template out explicitly; this was checked (the rendered prompt
   in Ollama's debug log had exactly the length of the harness's ChatML string, so the system turn
   is not duplicated).
2. **Mask the prompt out of the loss.** Without masking, the model is also trained to
   *predict the user's request*, which wastes capacity and, with templated requests, teaches it
   the templates. With `mask_prompt: true`, MLX-LM renders the conversation without the final
   assistant turn, takes its length as an offset, and only tokens after that offset contribute to
   the loss. `tests/test_mlx.py` checks this: decoding the tokens after the offset gives back
   the manifest and none of the request.

## 4. Why a mechanical evaluation beats an LLM judge here

An LLM judge asked "is this manifest correct for this request?" is slow, costs money, is
non-deterministic, has its own blind spots (it will happily accept `autoscaling/v2beta2`), and
cannot be unit-tested. Kubernetes YAML is about the most checkable output an LLM can produce, so
the harness checks it mechanically, in four gates:

1. **Parses**: `yaml.safe_load_all` yields one or more mappings.
2. **Valid**: `kubeconform -strict` against vendored JSON schemas for Kubernetes **1.33.0**.
   `-strict` rejects unknown fields, so an invented key fails. The schemas are in the repository,
   so the check is offline and pinned: the same manifest gets the same verdict next year.
3. **Spec match**: the request was generated from a *spec*, so every requested property is
   known. `spec_match.py` finds the output document of the right kind (preferring the right
   name) and checks each property *semantically*: `cpu: "1"` equals `1000m`, a selector may use
   `app:` or `app.kubernetes.io/name:`, a command may be split into `command` + `args`.
   Each property is a separate check, so failures are attributed (e.g. "image right, replicas
   wrong").
4. **Best practice**: when the request asks for hardening, probes, resource limits or labels,
   the block must be structurally complete (e.g. non-root **and** no privilege escalation **and**
   read-only root filesystem **and** all capabilities dropped).

"All checks" means all four gates pass. The harness is itself tested: the reference answers
score 100 % on every gate, garbage scores 0 %, and hand-written manifests in a different style
pass while single, deliberate mistakes fail exactly the check they should
(`tests/test_spec_match.py`).

What this cannot tell you: whether the manifest is *good* beyond what was asked (sensible
resource sizes, a PodDisruptionBudget, anti-affinity). Mechanical checks measure faithfulness
and validity; they are a floor, not a code review.

## 5. Overfitting to templates, and how the held-out set catches it

Synthetic data has a trap. If the training prompts come from a handful of sentence templates and
the test prompts come from the *same* templates with new numbers, a model can score highly by
learning "the word after *replicas* goes in `spec.replicas`" — which says nothing about whether
it understands a differently worded request. This is template overfitting.

Defences in this project, each enforced by a test (`tests/test_leakage.py`):

- **Disjoint phrasing.** Every clause type has separate train and test wordings ("scaled to 3
  replicas" vs "keep 3 instances up"), and test prompts are assembled differently (one short
  sentence per requirement instead of one comma-separated sentence).
- **Disjoint values.** Names, images, registries, namespaces, ports, env keys, hostnames,
  storage sizes and so on come from separate pools. Only genuine API enums (`NodePort`,
  `Forbid`, `ReadWriteOnce`) are shared, because the model must learn those exact spellings.
- **No overlapping prompts or resource names** across train, validation and test.
- **A hand-written out-of-template subset** (`data/ood.yaml`, 24 prompts): ticket shorthand,
  bullet lists, chatty requests, resource names and images never seen in training. This is the closest thing here to
  real user input.

It did catch it. Every training prompt that asks for a namespace contains the word "namespace". The
test wording "it should live in qa" does not. The base model got that right 23 times out of 31;
the fine-tuned model got it right 0 times out of 31. Fine-tuning did not merely fail to teach the
phrase, it **removed an ability the base model had**, because in training the keyword alone was
always enough.

Two lessons:

- **The validation loss gave no warning.** It fell to about 0.0001, because validation prompts use
  the training phrasings. A validation set can only detect overfitting to things it does not
  share with the training set.
- **Read the failures, not just the total.** The headline rose from 23% to 56%, which hides the
  regression. And the hand-written prompts scored *higher* (79%) than the synthetic ones (53%),
  only because none of them happens to use the two wordings that break the model.

## 6. Quantisation for serving

The fused model is bf16: 2 bytes per weight, about 3.1 GB. For serving, Ollama re-quantises it to
**q4_K_M** (llama.cpp's "k-quant", roughly 5 bits per weight on average, as some tensors keep higher
precision), giving a model of 986 MB. Smaller weights mean less memory
and, because single-stream decoding is memory-bandwidth-bound, faster tokens.

The cost is accuracy, and it should be measured rather than assumed. Here the quantised model passed
109 of 192 prompts against 108 for the bf16 MLX model, so no measurable overall cost, although
fewer replies were schema-valid (159 against 168). Note that this comparison changes two things at once (the weights'
precision *and* the inference engine: llama.cpp in Ollama vs MLX), so it measures "what you get
when you serve it this way", not the pure effect of quantisation.

Why not GGUF straight from MLX-LM? `mlx_lm.fuse --export-gguf` only supports the `llama`,
`mistral` and `mixtral` architectures (checked in `mlx_lm/fuse.py`); Qwen2 is not on the list.
Ollama 0.33 imports the fused safetensors directory directly and quantises on import, which
avoids building llama.cpp.

## 7. File tour

```
k8sllm/
  generator.py    spec -> natural-language request; separate train/test pools and phrasings
  render.py       spec -> reference manifest (the training target)
  prompt.py       the one system prompt, chat-message builder, YAML extraction from replies
  spec_match.py   semantic, per-property comparison of a parsed manifest with a spec
  kubeconform.py  wrapper: offline, strict, pinned-version schema validation of many files at once
  resume.py       crash-safe storage of replies, so an interrupted evaluation can continue
  score.py        per-example gates + aggregate pass rates by gate / task / check / subset
scripts/
  build_dataset.py  writes data/mlx (training format) and data/examples (records with specs)
  model_path.py     resolves the pinned Hugging Face snapshot of the base model
  train.py          restartable mlx_lm LoRA training; records losses, wall time, peak memory
  evaluate.py       batched greedy generation with MLX, then scoring
  eval_ollama.py    same prompts and scoring against the exported Ollama model
  rescore.py        re-scores saved replies after a scorer change
  analyse.py        failure analysis -> results/analysis.json
  report.py         results/*.json -> results/RESULTS.md
  fetch_schemas.sh  re-downloads the vendored Kubernetes JSON schemas
configs/          LoRA hyper-parameters (rank 8)
data/ood.yaml     24 hand-written out-of-template evaluation prompts with specs
schemas/          kubeconform JSON schemas for Kubernetes v1.33.0 (strict)
exports/Modelfile Ollama model definition (ChatML template, system prompt, greedy decoding)
results/          summaries, per-example predictions, training curves
tests/            generator, leakage, spec matcher, kubeconform, scoring, prompt, MLX template
```

## 8. Ten interview questions, with answers

**1. Why fine-tune rather than just prompt a bigger model?**
A bigger model would likely do better zero-shot, but it costs more to run and still needs
guard-rails. The point here is to see how far a 1.5 B model, small enough for a laptop, can be
pushed on a narrow task. Prompting alone got it from 23% to 30%; fine-tuning got it to 56%. A
larger model was not tested, so this project cannot say which route is cheaper overall.

**2. How do you know the improvement is not just memorisation of the training set?**
The test set uses different phrasings, different sentence structure and different parameter
values, enforced by tests, and there is a hand-written subset in styles the generator never
produces. It improved on those too (9 to 19 of 24), so it is not pure memorisation. But it did
partly overfit: two test wordings that never occur in training dropped to zero. See section 5.

**3. What does `mask_prompt` do and why does it matter?**
It excludes the system and user tokens from the loss, so gradient only comes from the answer.
Otherwise the model also learns to generate requests, wasting capacity and, with synthetic
prompts, rewarding it for learning the prompt templates.

**4. Why kubeconform with `-strict`, and why vendor the schemas?**
`-strict` turns unknown fields into errors, catching hallucinated keys that the API server would
reject or silently drop. Vendoring pins the Kubernetes version and makes CI offline and
deterministic; a schema registry outage or a new upstream release cannot change the score.

**5. A manifest passes kubeconform. Is it correct?**
Not necessarily. It is schema-valid. It may have the wrong image, the wrong port, a selector that
matches nothing, or no resource limits. That is why the harness has the spec-match and
best-practice gates, and why the README says a valid manifest is not necessarily a good one.

**6. How did you choose LoRA rank and which layers to adapt?**
Rank 8 on every linear layer in all 28 blocks is a common, cheap starting point. A higher rank was
considered and dropped: the rank-8 model already reached a validation loss of about 0.0001, so
capacity to fit the data was not the bottleneck. The variety of the training data was, and a
bigger adapter would not change that.

**7. Why temperature 0 for every run?**
To make comparisons fair and reproducible: the only things that differ between runs are the
weights (and, for the few-shot baseline, the two in-context examples). Sampling would add noise
that needs many seeds to average out.

**8. What would you change to use this in production?**
Train on real, reviewed manifests from your own repositories (with secrets scrubbed) instead of
synthetic ones; add policy checks (e.g. Kyverno or OPA rules) as extra gates; add a
`kubectl apply --dry-run=server` gate against a real cluster for admission webhooks; keep the
model behind a human review step; and monitor the pass rates on live traffic.

**9. Why did training run out of memory without gradient checkpointing, and what does
checkpointing trade?**
Backpropagation keeps every layer's activations from the forward pass. Observed here: batch 4
without checkpointing died with a Metal out-of-memory error at step 3 of a smoke run; with
checkpointing the same run peaked at about 6 GB. The exact allocation that failed was not
profiled. Gradient checkpointing stores only some activations and recomputes the rest during the backward
pass: less memory, roughly one extra forward pass of compute.

**10. What does quantising to 4 bits cost, and how would you decide if it is acceptable?**
Some accuracy, in exchange for roughly a third of the memory and faster decoding. Decide with the
same task evaluation, not a generic benchmark: this project runs the identical harness against
the q4_K_M Ollama model and compares pass rates with the bf16 model (109 against 108 here). If
the drop on the gates you care about is within your tolerance, ship the smaller model.
