# k8s-manifest-llm

[![CI](https://github.com/Developer1010x/k8s-manifest-llm/actions/workflows/ci.yml/badge.svg)](https://github.com/Developer1010x/k8s-manifest-llm/actions/workflows/ci.yml)

Fine-tunes a small open model (Qwen2.5-1.5B-Instruct) with LoRA to turn plain-English requests
into Kubernetes manifests, then measures the change **mechanically**: does the YAML parse, does
it pass `kubeconform -strict` against pinned Kubernetes 1.33 schemas, and does it contain every
value the request asked for? There is no LLM judge. Training, evaluation and serving all run on a
24 GB Apple M4.

| All checks pass, 192 held-out prompts | |
|---|---|
| Base model, zero-shot | 22.9% (44) |
| Base model, 2 examples in the prompt | 29.7% (57) |
| **LoRA fine-tune** | **56.2% (108)** |
| LoRA fine-tune, 4-bit in Ollama | 56.8% (109) |

The gain is large, and so is the catch: the fine-tune **made some requests worse**. "It should
live in qa" got the right namespace from the base model 23 times out of 31, and from the tuned
model 0 times out of 31. [Failure analysis](#failure-analysis) explains why.

**Download the model** from Hugging Face:
[full model](https://huggingface.co/Developer1010x/k8s-manifest-llm-1.5b) (2.9 GB) or
[LoRA adapter only](https://huggingface.co/Developer1010x/k8s-manifest-llm-1.5b-lora) (35 MB). Check every
manifest it writes before you apply it.

New to fine-tuning? [EXPLAINED.md](EXPLAINED.md) teaches the ideas behind each step.

## Why

Asked for a manifest, a small general model usually gets close, but "close" does not deploy: it
uses removed APIs (`autoscaling/v2beta2`), writes numeric env values that the API rejects, or
adds containers nobody asked for. Those errors are all machine-checkable, which makes this a good
task for asking a precise question: **how much does a small LoRA fine-tune help, and does the
help survive requests worded unlike the training data?**

## How it works

```mermaid
flowchart LR
    spec[Random spec] --> prompt[Request in English]
    spec --> manifest[Reference manifest]
    prompt & manifest --> train[2,240 training pairs]
    train --> lora[MLX-LM LoRA]
    base[Qwen2.5-1.5B-Instruct] --> lora --> tuned[Base + adapter]
    tuned --> fuse[Fuse] --> ollama[Ollama q4_K_M]

    test[168 held-out prompts<br/>+ 24 hand-written] --> gen[Greedy generation]
    base --> gen
    tuned --> gen
    ollama --> gen
    gen --> g1[1. YAML parses] --> g2[2. kubeconform -strict] --> g3[3. Spec match] --> g4[4. Requested best practice]
```

Each example starts as a *spec* (kind, name, image, ports...). The generator writes the request
from the spec and the renderer writes the manifest, so the right answer is always known. Ten
kinds are covered (Deployment, Service, ConfigMap, Secret, Ingress, HorizontalPodAutoscaler,
CronJob, StatefulSet, PersistentVolumeClaim, NetworkPolicy) plus four multi-document combinations.

## Quickstart

Needs an Apple Silicon Mac, [uv](https://docs.astral.sh/uv/) and
[kubeconform](https://github.com/yannh/kubeconform). The base model is a 3.1 GB download.

```bash
brew install kubeconform
make setup         # install locked dependencies
make data          # build the dataset (deterministic)
make test          # all tests; `make test-fast` skips the ones needing MLX
make experiments   # baselines, training and evaluation; safe to interrupt and re-run
```

## Results

192 prompts: 168 synthetic held-out plus 24 hand-written. Every run uses greedy decoding, at most
1,024 new tokens, and the same system prompt. Full tables by task and by check are in
[results/RESULTS.md](results/RESULTS.md); every reply is in `results/*/predictions.jsonl`.

| | Base, zero-shot | Base, few-shot | **LoRA** | LoRA, Ollama q4_K_M |
|---|---|---|---|---|
| YAML parses | 94.8% (182) | 93.2% (179) | **100.0% (192)** | 100.0% (192) |
| `kubeconform -strict` | 56.2% (108) | 55.7% (107) | **87.5% (168)** | 82.8% (159) |
| Spec match (every requested value) | 39.6% (76) | 45.3% (87) | **59.9% (115)** | 60.9% (117) |
| Best practice, where requested (56) | 41.1% (23) | 69.6% (39) | **94.6% (53)** | 87.5% (49) |
| **All checks pass** | 22.9% (44) | 29.7% (57) | **56.2% (108)** | 56.8% (109) |
| – synthetic (168) | 20.8% (35) | 28.0% (47) | **53.0% (89)** | 54.2% (91) |
| – hand-written (24) | 37.5% (9) | 41.7% (10) | **79.2% (19)** | 75.0% (18) |

Spec match is all-or-nothing per prompt. Counting each of the 1,631 individual checks instead,
zero-shot passes 77.9% and LoRA 92.5%. Against zero-shot, LoRA fixed 74 prompts and broke 10.

**Training:** rank 8 on all 28 layers, 9,232,384 trainable parameters (0.60% of the base model),
600 iterations at batch size 4 over 2,240 examples. It took 97.5 minutes including validation and
peaked at 6.4 GB. Validation loss fell from 0.478 to 0.0001.

### Before and after

Hand-written prompt: *"The checkout-api deployment falls over at peak. Give me an autoscaler called
checkout-api-hpa: never fewer than 3 pods, never more than 30, scale on 55% CPU."*

<table>
<tr><th>Base model: fails</th><th>Fine-tuned: passes every check</th></tr>
<tr><td>

```yaml
apiVersion: autoscaling/v2beta2
kind: HorizontalPodAutoscaler
metadata:
  name: checkout-api-hpa
spec:
  scaleTargetRef:
    apiVersion: apps/v1
    kind: Deployment
    name: checkout-api
  minReplicas: 3
  maxReplicas: 30
  targetCPUUtilizationPercentage: 55
```

</td><td>

```yaml
apiVersion: autoscaling/v2
kind: HorizontalPodAutoscaler
metadata:
  name: checkout-api-hpa
  labels:
    app.kubernetes.io/name: checkout-api-hpa
spec:
  scaleTargetRef:
    apiVersion: apps/v1
    kind: Deployment
    name: checkout-api
  minReplicas: 3
  maxReplicas: 30
  metrics:
  - type: Resource
    resource:
      name: cpu
      target:
        type: Utilization
        averageUtilization: 55
```

</td></tr>
</table>

The base model uses an API version removed in Kubernetes 1.26, and a field from a different one.

## Failure analysis

The fine-tuned model fails 84 of 192 prompts. The counts below come from
[results/analysis.json](results/analysis.json) (`make report`).

**Why do the synthetic prompts score lower (53%) than the hand-written ones (79%)?** Two wordings
account for it. "Live in / belongs in X" asks for a namespace and "provision it from X" for a
storage class, without naming either.

| Prompts | Base, zero-shot | LoRA |
|---|---|---|
| Synthetic, using one of those wordings (51) | 8 | **0** |
| Synthetic, all others (117) | 27 | **89 (76%)** |
| Hand-written (24) | 9 | **19 (79%)** |

With those set aside, the two sets score about the same. No hand-written prompt uses either wording.

**Is it the model, the prompts or the scorer?** Mostly the model, partly the prompts:

| Correct value for... | Base, zero-shot | Base, few-shot | LoRA |
|---|---|---|---|
| namespace: "it should live in X" | 23/31 | 27/31 | **0/31** |
| namespace: "the whole lot belongs in X" | 5/26 | 14/26 | **0/26** |
| namespace: "under the X ns" | 13/17 | 14/17 | **17/17** |
| storage class: "provision it from X" | 6/13 | 4/13 | **0/13** |

- **Model.** Every training prompt with a namespace contains the word "namespace". The base model
  understood "it should live in X"; after fine-tuning the same words produce no namespace at all.
  The model learned the keyword as a shortcut.
- **Prompts.** The base model also struggles with "the whole lot belongs in X" and "provision it
  from X", so those are genuinely unclear. They were kept, because rewording a test after seeing
  the scores would invalidate it.
- **Scorer.** An audit of near-miss replies found one bug: loading every ConfigMap key with
  `configMapKeyRef` was marked wrong although it is equivalent to `envFrom`. After fixing it, all
  runs were rescored from their saved replies. Zero-shot rose from 43 to 44, few-shot from 56 to
  57, and the fine-tuned runs did not change.

Other failures that remain:

| Request | Fine-tuned output | Cause |
|---|---|---|
| "Mountable as ReadOnlyMany" | `ReadWriteMany` (0 of 7 right) | `ReadOnlyMany` never appears in training |
| "from 5 to 20 pods" | `minReplicas: 2` | training minimums were only 1, 2 or 3 |
| "CURRENCY set to on" | `CURRENCY: on`, a boolean in YAML | no training value was a YAML boolean word |
| `"wiki" deployment (requarks/wiki:2.5...` | `name: requarks/wiki` | the name was taken from the image |

**Did it train for too long?** Training loss is near zero by iteration 100, so that checkpoint was
evaluated afterwards as a diagnostic. It scores lower overall (46.9%) and loses the namespace in
the same way (2/31 for "it should live in X"), so stopping early does not fix the shortcut. More varied
training phrasings are the likely remedy. The 600-iteration model was fixed as the headline before any
evaluation. Validation could not have warned of this: it shares the training phrasings, so its
loss falls to almost nothing.

**What did 4-bit quantisation cost?** Overall, nothing measurable (108 against 109), but the mix
moved: schema-valid replies fell from 168 to 159. This also swaps MLX for Ollama's engine, so it
is not the effect of precision alone.

## Serving

MLX-LM fuses the adapter and Ollama imports and quantises the result to a 986 MB model. A real
request and reply:

```console
$ curl -s http://127.0.0.1:11434/api/generate -d '{"model": "k8s-manifest-qwen2.5-1.5b", "stream": false, "prompt": "Create an HPA named shop-api in the retail namespace for deployment shop-api, between 2 and 6 replicas at 70% average CPU."}' | jq -r .response
apiVersion: autoscaling/v2
kind: HorizontalPodAutoscaler
metadata:
  name: shop-api
  namespace: retail
  labels:
    app.kubernetes.io/name: shop-api
spec:
  scaleTargetRef:
    apiVersion: apps/v1
    kind: Deployment
    name: shop-api
  minReplicas: 2
  maxReplicas: 6
  metrics:
  - type: Resource
    resource:
      name: cpu
      target:
        type: Utilization
        averageUtilization: 70
```

## Design decisions & trade-offs

- **Synthetic data.** Templates make the data licence-clean and every answer known, and cost
  realism. Test prompts use different wording, sentence structure and values from training, and
  tests fail if the two ever overlap.
- **Spec match, not text match.** The evaluator compares parsed values, so `cpu: "1"` equals
  `1000m` and any selector label key is accepted. Comparing text would reward the fine-tuned
  model merely for learning the reference's house style.
- **Prompts state everything that is scored.** Multi-resource prompts name the shared resource
  name and namespace explicitly. Otherwise the base model would be marked down for guessing
  wrong about something it was never told.
- **Lenient on fences.** Markdown code fences are stripped from every model's reply before
  scoring. Failing the base model for them would inflate the improvement.
- **Vendored schemas.** Validation is offline and pinned to one Kubernetes version, at a cost of
  3.7 MB in the repository.
- **Restartable runs.** Evaluation saves every batch. Training checkpoints the adapter, optimiser
  and RNG state, because MLX-LM's own resume restores only the weights. In a four-step check, an
  interrupted run ended with weights identical to an uninterrupted one.
- **Safetensors to Ollama, not GGUF.** MLX-LM 0.32.2 exports GGUF only for Llama, Mistral and
  Mixtral, so the fused Qwen2 weights are imported by Ollama, which quantises them.

## Reproducing the results

```bash
make experiments             # results/<run>/summary.json, results/train-*.json, results/RESULTS.md
ollama serve &               # if Ollama is not already running
make export eval-ollama      # fuse the rank-8 adapter, build the Ollama model, evaluate it
make report                  # refresh results/RESULTS.md
```

The base model is pinned to a Hugging Face revision, dependencies by `uv.lock`, and the dataset by
its seed. Small numerical differences between machines and MLX versions can still change
individual replies.

## Limitations

- **The test set is still synthetic.** Its wording differs from training, but the same generator
  wrote both. Only the 24 hand-written prompts are independent of it, and the same person wrote
  those and the generator. 24 is too few to separate small differences.
- **Schema-valid is not the same as deployable.** JSON schemas do not check naming rules, so the
  illegal name `requarks/wiki` passed kubeconform and only the spec match caught it.
- **Schema-valid is not the same as good.** The checks say whether a manifest is valid and
  faithful to the request. They do not judge resource sizing, availability or security beyond
  what was asked, and nothing was applied to a cluster.
- **Extra content is not penalised.** A valid resource or container that nobody requested passes,
  unless a check on it was requested.
- **Narrow scope.** Ten kinds, a fixed set of options, English only, and no editing of existing
  manifests.
- **One training run, one seed.** There is no error bar from repeating it, and other ranks were not
  tried.
- **A 1.5B model makes mistakes.** Review its output before applying it.

## Licences

- **Code, generated data and hand-written prompts**: [MIT](LICENSE).
- **Base model**: [Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct),
  Apache 2.0. The fine-tuned weights are on Hugging Face under the same licence, not in this
  repository.
- **JSON schemas** in `schemas/`: from
  [yannh/kubernetes-json-schema](https://github.com/yannh/kubernetes-json-schema), Apache 2.0,
  copyright Gareth Rushgrove and Yann Hamon.
