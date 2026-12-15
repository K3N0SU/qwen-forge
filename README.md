# qwen-forge

QLoRA fine-tuning of Qwen3-4B-Instruct-2507 on one 12 GB GPU for two jobs:

1. **Reading network packets.** Given a hex dump of one Ethernet frame, pull out specific fields as JSON
   (DNS transaction id and query name, HTTP method and Host, MQTT topic and packet id, TLS SNI, ...) or
   explain the frame layer by layer.
2. **Writing Java.** Solve a programming task in a single Java code block.

The packet data is not scraped or synthetic. It comes from real HTTP, DNS, MQTT and TLS traffic captured
with tcpdump for this project, labelled by a hand-written decoder ([qwen_forge/packets.py](qwen_forge/packets.py))
that was checked against tshark on every field it labels.

![Training mix and tshark agreement](docs/dataset.png)

## What a training example looks like

```
Below is a hex dump of one Ethernet frame captured on a Linux host.

0000  00 15 5d 94 31 40 00 15 5d b5 4b cf 08 00 45 00
0010  00 34 11 81 40 00 40 11 47 03 ac 1f 34 14 01 01
0020  01 01 c3 38 00 35 00 20 e2 66 7c 2e 01 00 00 01
0030  00 00 00 00 00 00 02 77 33 03 6f 72 67 00 00 06
0040  00 01

Decode the frame and return a JSON object with exactly these keys: transaction_id, qr, qname, qtype,
rd, edns, src_ip, dst_port. Use null for fields that are not present. Reply with the JSON object only.
```

```json
{"transaction_id": "0x7c2e", "qr": "query", "qname": "w3.org", "qtype": "SOA", "rd": true, "edns": false, "src_ip": "172.31.52.20", "dst_port": 53}
```

The requested keys are drawn at random from what the decoder found, so the model has to read the bytes
rather than memorise one output format.

## Data

| Source | How it was made | Rows |
|---|---|---|
| Packets | `captures/traffic_gen.py` drives a local HTTP server, DNS lookups against public resolvers (1.1.1.1, 8.8.8.8, 9.9.9.9), an MQTT broker (3.1.1 and 5.0 clients, QoS 0/1/2, retained messages, wills) and TLS 1.2/1.3 handshakes; `captures/capture.sh` records them with tcpdump | 5,444 frames: 1,000 HTTP, 1,194 DNS, 2,727 MQTT, 523 TLS |
| Java | Magicoder-OSS-Instruct-75K samples whose answer is one Java block. Of 4,021 after dedupe, the 1,333 that compile with `javac` are kept | 1,233 train, 100 held out |

`qwen_forge/build_dataset.py` splits the packet data **by TCP/UDP flow**, not by frame, so no connection
has frames on both sides of the split (1,363 training flows, 148 eval flows, overlap 0). Per protocol it
keeps 650 training examples (TLS has fewer frames, so 478) and 60 eval frames (TLS 45). The final training
set has 3,661 examples.

`captures/crosscheck.py` reruns every capture through tshark and compares it with the decoder field by
field. The right-hand chart above is its output: every checked field agrees.

## Training

- 4-bit NF4 base weights with double quantization (bitsandbytes), bf16 compute
- LoRA rank 32, alpha 64, dropout 0.05, on all attention and MLP projections
  (`q k v o gate up down`)
- Loss only on answer tokens; prompts are masked
- Paged 8-bit AdamW, learning rate 2e-4, effective batch 8, gradient checkpointing, sequences up to 2,304
  tokens
- A held-out loss is logged every 100 steps

`qwen_forge/dpo.py` adds an optional preference stage on top. It samples several answers per prompt from
the fine-tuned model, scores them automatically (fraction of JSON fields correct, or whether the Java
compiles), and trains on the best and worst pair with the DPO loss.

## Evaluation

`qwen_forge/evaluate.py` runs the same tests on the base model and on the fine-tuned adapter:

- **Packet fields:** 225 held-out frames from flows the model never saw. Reports per-field accuracy and
  exact match (every field right), overall and per protocol.
- **Packet fields with retrieval:** the same frames with the three most relevant protocol notes (Ethernet,
  IPv4, TCP, UDP, DNS, HTTP, MQTT, TLS header layouts from the RFCs) added to the prompt. Retrieval is
  BM25, written in [qwen_forge/rag.py](qwen_forge/rag.py). This separates "doesn't know the format" from
  "can't apply it".
- **Java:** 30 hand-written tasks (run-length encoding, bracket matching, interval merging, Roman numerals,
  big-number addition, topological sort, Dijkstra, IPv4 and CIDR checks, ...). Each answer is compiled
  with `javac` and run against the task's own tests. Reports greedy pass@1 and, with `--samples n`,
  unbiased pass@1 and pass@5.
- **Java loss:** answer-token loss on the 100 held-out Magicoder samples.

`qwen_forge/infer.py --bench` measures generation speed of the 4-bit model with the adapter attached, and
`--merge-to` writes a merged model.

## Run it

Python 3.11+, a CUDA build of PyTorch (for example
`pip install torch --index-url https://download.pytorch.org/whl/cu130`), a JDK for the Java tests, and Linux
or WSL with tcpdump and tshark to record new captures.

```
pip install -r requirements.txt

bash captures/capture.sh data/pcaps
python captures/crosscheck.py
python -m qwen_forge.java_data
python -m qwen_forge.build_dataset
python -m qwen_forge.datachart

python -m qwen_forge.evaluate --name base --rag --samples 10
python -m qwen_forge.train --out out/qlora-r32
python -m qwen_forge.evaluate --adapter out/qlora-r32/adapter --name r32 --rag --samples 10
python -m qwen_forge.plot out/qlora-r32

python -m qwen_forge.dpo sample --adapter out/qlora-r32/adapter
python -m qwen_forge.dpo train --adapter out/qlora-r32/adapter
python -m qwen_forge.infer --adapter out/qlora-r32/adapter --bench
```

`python -m qwen_forge.train --limit 16 --max-steps 3` is a quick check that everything loads.

## Tests

```
pytest
```

10 tests: the decoder on a UDP frame, a DNS query, a DNS response with name compression, an HTTP request
and response, an MQTT QoS 1 PUBLISH split across TCP segments, an MQTT 5 CONNECT and a TLS ClientHello, plus
the hex dump format, the answer-scoring helpers and BM25 retrieval.

## License

MIT. See [LICENSE](LICENSE).
