
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from qwen_forge.packets import decode_pcap, parse_l2_l4

FIELDS = {
    "http": [("http.request.method", "method"), ("http.request.uri", "target"),
             ("http.host", "host"), ("http.response.code", "status_code")],
    "dns": [("dns.qry.name", "qname"), ("dns.flags.rcode", "rcode_num"), ("dns.id", "transaction_id"),
            ("dns.count.answers", "ancount")],
    "mqtt": [("mqtt.topic", "topic"), ("mqtt.clientid", "client_id"), ("mqtt.kalive", "keep_alive"),
             ("mqtt.msgid", "packet_id")],
    "tls": [("tls.handshake.extensions_server_name", "sni"), ("tls.handshake.ciphersuite", "cipher_suite_count")],
}
RCODES = {"NOERROR": "0", "FORMERR": "1", "SERVFAIL": "2", "NXDOMAIN": "3", "NOTIMP": "4", "REFUSED": "5"}


def wsl_path(p: Path) -> str:
    s = str(p.resolve()).replace("\\", "/")
    return "/mnt/" + s[0].lower() + s[2:]


def tshark(pcap: Path, fields):
    args = ["wsl", "-d", "Ubuntu-24.04", "--", "tshark", "-r", wsl_path(pcap), "-T", "fields",
            "-e", "frame.number"]
    for f, _ in fields:
        args += ["-e", f]
    if "mqtt" in pcap.name:
        args += ["-d", "tcp.port==1883,mqtt"]
    out = subprocess.run(args, capture_output=True, text=True, check=True).stdout
    rows = {}
    for line in out.splitlines():
        parts = line.split("\t")
        rows[int(parts[0])] = parts[1:]
    return rows


def main(pcap_dir):
    from scapy.utils import RawPcapReader
    report = {}
    for proto, fields in FIELDS.items():
        pcap = Path(pcap_dir) / f"{proto}.pcap"
        ts = tshark(pcap, fields)
        mine = {}
        decoded = {id(raw): d for raw, d in []}
        frames = [bytes(r) for r, _ in RawPcapReader(str(pcap))]
        dec = decode_pcap(str(pcap), proto)
        lookup = {raw: d for raw, d in dec}
        for i, fr in enumerate(frames, start=1):
            if fr in lookup:
                mine[i] = lookup[fr]
        agree = {k: [0, 0] for _, k in fields}
        for num, d in mine.items():
            vals = ts.get(num)
            if vals is None:
                continue
            for (tf, key), tv in zip(fields, vals):
                if key == "rcode_num":
                    if d.fields.get("qr") != "response":
                        continue
                    ours = RCODES.get(d.fields["rcode"])
                elif key == "cipher_suite_count":
                    if "cipher_suite_count" not in d.fields:
                        continue
                    ours = str(d.fields["cipher_suite_count"])
                    tv = str(len(tv.split(","))) if tv else ""
                elif key == "transaction_id":
                    ours = d.fields[key]
                else:
                    if key not in d.fields or d.fields[key] is None:
                        continue
                    ours = str(d.fields[key])
                if tv == "":
                    continue
                if key != "cipher_suite_count":
                    tv = tv.split(",")[0]
                agree[key][1] += 1
                agree[key][0] += int(ours == tv)
        report[proto] = {k: f"{a}/{n}" for k, (a, n) in agree.items()}
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data/pcaps")
