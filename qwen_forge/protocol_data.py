
from __future__ import annotations

import json
import random

from .packets import Decoded

MAX_FRAME = 640


def hexdump(frame: bytes) -> str:
    lines = []
    for i in range(0, len(frame), 16):
        chunk = frame[i:i + 16]
        lines.append(f"{i:04x}  " + " ".join(f"{b:02x}" for b in chunk))
    return "\n".join(lines)


def tls_trim(frame: bytes, d: Decoded) -> tuple[bytes, int]:
    l4_start = len(frame) - d.l3l4["payload_len"]
    end = l4_start + 9 + d.fields["handshake_length"]
    return frame[:end], len(frame) - end


def extract_spec(d: Decoded, rng: random.Random) -> dict:
    f, n = d.fields, d.l3l4
    common = {"src_ip": n["src_ip"], "dst_ip": n["dst_ip"], "src_port": n["src_port"],
              "dst_port": n["dst_port"], "transport": n["transport"]}
    if d.protocol == "http" and d.kind == "request":
        spec = {"method": f["method"], "path": f["path"], "query": f["query"], "host": f["host"],
                "user_agent": f["user_agent"], "content_type": f["content_type"],
                "content_length": f["content_length"]}
    elif d.protocol == "http":
        spec = {"status_code": f["status_code"], "reason": f["reason"], "content_type": f["content_type"],
                "content_length": f["content_length"], "location": f["location"]}
    elif d.protocol == "dns":
        spec = {"transaction_id": f["transaction_id"], "qr": f["qr"], "qname": f["qname"],
                "qtype": f["qtype"], "rd": f["rd"]}
        if f["qr"] == "response":
            first = f["answers"][0] if f["answers"] else None
            spec.update({"rcode": f["rcode"], "ancount": f["ancount"],
                         "first_answer_type": first["type"] if first else None,
                         "first_answer_data": first["data"] if first else None})
        else:
            spec["edns"] = f["edns"]
    elif d.protocol == "mqtt":
        spec = {k: v for k, v in f.items() if k != "remaining_length"}
        spec["remaining_length"] = f["remaining_length"]
    elif d.kind == "ClientHello":
        spec = {"handshake_type": "ClientHello", "sni": f.get("sni"), "alpn": f.get("alpn"),
                "supported_versions": f.get("supported_versions"),
                "cipher_suite_count": f["cipher_suite_count"],
                "first_cipher_suite": f["cipher_suites"][0]}
    else:
        spec = {"handshake_type": "ServerHello", "negotiated_version": f["negotiated_version"],
                "cipher_suite": f["cipher_suite"], "key_share_group": f.get("key_share_group"),
                "alpn": f.get("alpn")}
    for k in rng.sample(list(common), 2):
        spec[k] = common[k]
    return spec


def extract_prompt(hex_text: str, keys: list[str], note: str = "") -> str:
    return (
        "Below is a hex dump of one Ethernet frame captured on a Linux host"
        f"{note}.\n\n{hex_text}\n\n"
        "Decode the frame and return a JSON object with exactly these keys: "
        + ", ".join(keys)
        + ". Use null for fields that are not present. Reply with the JSON object only."
    )


def _l3l4_text(n: dict) -> list[str]:
    df = "DF (Don't Fragment) set" if n["dont_fragment"] else "DF not set"
    lines = ["Ethernet II header (14 bytes), EtherType 0x0800, so the payload is IPv4.",
             f"IPv4: header {n['ip_header_len']} bytes, total length {n['ip_total_length']}, "
             f"TTL {n['ttl']}, identification {n['ip_id']}, "
             f"{df}, "
             f"{n['src_ip']} -> {n['dst_ip']}."]
    if n["transport"] == "TCP":
        lines.append(f"TCP: {n['src_port']} -> {n['dst_port']}, flags {'+'.join(n['tcp_flags'])}, "
                     f"seq {n['seq']}, ack {n['ack']}, window {n['window']}, header "
                     f"{n['tcp_header_len']} bytes, {n['payload_len']} bytes of payload.")
    else:
        lines.append(f"UDP: {n['src_port']} -> {n['dst_port']}, length {n['udp_length']} "
                     f"({n['payload_len']} bytes of payload).")
    return lines


def explain_answer(d: Decoded) -> str:
    f, n = d.fields, d.l3l4
    lines = _l3l4_text(n)
    if d.protocol == "http" and d.kind == "request":
        lines.append(f"HTTP/1.1 request (port {n['dst_port']} is the server): method {f['method']}, "
                     f"target {f['target']}, version {f['version']}.")
        hdr = [f"Host: {f['host']}"]
        if f["user_agent"]:
            hdr.append(f"User-Agent: {f['user_agent']}")
        if f["content_type"]:
            hdr.append(f"Content-Type: {f['content_type']}")
        if f["content_length"] is not None:
            hdr.append(f"Content-Length: {f['content_length']}")
        if f["has_authorization"]:
            hdr.append("an Authorization header (credentials are present in clear text)")
        lines.append(f"{f['header_count']} header fields, including " + "; ".join(hdr) + ".")
        if f["query"]:
            lines.append(f"The query string is {f['query']}.")
        lines.append(f"Summary: a client asks the server to {f['method']} {f['path']}.")
    elif d.protocol == "http":
        lines.append(f"HTTP response: {f['version']} {f['status_code']} {f['reason']}.")
        if f["content_type"]:
            lines.append(f"Content-Type {f['content_type']}, Content-Length {f['content_length']}.")
        if f["location"]:
            lines.append(f"Location header redirects to {f['location']}.")
        if f["server"]:
            lines.append(f"Server header: {f['server']}.")
        cls = {2: "success", 3: "redirection", 4: "client error", 5: "server error"}[f["status_code"] // 100]
        lines.append(f"Summary: the server answers with a {cls} status ({f['status_code']}).")
    elif d.protocol == "dns":
        lines.append(f"DNS {f['qr']} (UDP port 53 is DNS), transaction ID {f['transaction_id']}, "
                     f"opcode {f['opcode']} (standard query), RD={int(f['rd'])}, RA={int(f['ra'])}, "
                     f"AA={int(f['aa'])}, TC={int(f['tc'])}, rcode {f['rcode']}.")
        lines.append(f"Counts: QDCOUNT {f['qdcount']}, ANCOUNT {f['ancount']}, NSCOUNT {f['nscount']}, "
                     f"ARCOUNT {f['arcount']}.")
        lines.append(f"Question: {f['qname']} type {f['qtype']} class {f['qclass']}.")
        for a in f["answers"][:4]:
            lines.append(f"Answer: {a['name']} {a['type']} TTL {a['ttl']}"
                         + (f" -> {a['data']}" if a["data"] else "") + ".")
        if f["edns"]:
            lines.append("An OPT record in the additional section means EDNS(0) is in use.")
        if f["qr"] == "query":
            lines.append(f"Summary: the client asks {n['dst_ip']} for the {f['qtype']} records of {f['qname']}.")
        else:
            lines.append(f"Summary: the resolver answers with {f['rcode']} and {f['ancount']} answer record(s).")
    elif d.protocol == "mqtt":
        lines.append(f"MQTT {f['packet_type']} control packet (TCP port 1883 is MQTT), "
                     f"remaining length {f['remaining_length']} bytes.")
        if f["packet_type"] == "CONNECT":
            lines.append(f"Protocol {f['protocol_name']} level {f['protocol_level']} (MQTT {f['mqtt_version']}), "
                         f"keep-alive {f['keep_alive']} s, client ID '{f['client_id']}', clean session "
                         f"{f['clean_session']}, username flag {f['username_flag']}, will flag {f['will_flag']}.")
            if f["will_flag"]:
                lines.append(f"Will message on topic {f.get('will_topic')} with QoS {f['will_qos']}, "
                             f"retain {f['will_retain']}.")
        elif f["packet_type"] == "PUBLISH":
            lines.append(f"Topic '{f['topic']}', QoS {f['qos']}, retain {f['retain']}, DUP {f['dup']}"
                         + (f", packet identifier {f['packet_id']}" if "packet_id" in f else "")
                         + f", payload '{f['payload']}'.")
        elif f["packet_type"] in ("SUBSCRIBE", "UNSUBSCRIBE"):
            lines.append(f"Packet identifier {f['packet_id']}, topic filters: "
                         + ", ".join(t["filter"] + (f" (QoS {t['qos']})" if "qos" in t else "")
                                     for t in f["topic_filters"]) + ".")
        elif f["packet_type"] == "CONNACK":
            code = f.get("return_code", f.get("reason_code"))
            lines.append(f"Session present {f['session_present']}, code {code} "
                         f"({'accepted' if code == 0 else 'refused'}).")
        elif "packet_id" in f:
            lines.append(f"Packet identifier {f['packet_id']}.")
            if f["packet_type"] in ("PUBREC", "PUBREL", "PUBCOMP"):
                lines.append("This is part of the QoS 2 PUBLISH -> PUBREC -> PUBREL -> PUBCOMP exchange.")
    else:
        lines.append(f"TLS record: content type 22 (handshake), record version {f['record_version']}, "
                     f"length {f['record_length']}. Handshake message {d.kind}, length {f['handshake_length']}, "
                     f"legacy_version {f['legacy_version']}, session ID length {f['session_id_length']}.")
        if d.kind == "ClientHello":
            lines.append(f"{f['cipher_suite_count']} cipher suites offered, starting with "
                         + ", ".join(f["cipher_suites"][:3]) + ".")
            if f.get("sni"):
                lines.append(f"server_name extension (SNI): {f['sni']}.")
            if f.get("alpn"):
                lines.append("ALPN offers " + ", ".join(f["alpn"]) + ".")
            if f.get("supported_versions"):
                lines.append("supported_versions: " + ", ".join(f["supported_versions"]) + ".")
            if f.get("supported_groups"):
                lines.append("supported_groups: " + ", ".join(f["supported_groups"][:5]) + ".")
            lines.append(f"{f['extension_count']} extensions in total.")
        else:
            lines.append(f"Server selected {f['cipher_suite']}; negotiated version {f['negotiated_version']}"
                         + (f" (via supported_versions)" if f.get("selected_version") else " (from legacy_version)")
                         + (f", key share group {f['key_share_group']}" if f.get("key_share_group") else "") + ".")
    return "\n".join(lines)


def build_examples(frame: bytes, d: Decoded, rng: random.Random, task: str) -> dict | None:
    note = ""
    if d.protocol == "tls":
        frame, cut = tls_trim(frame, d)
        if cut:
            note = f" (only the first {len(frame)} bytes are shown; {cut} more bytes of the segment follow)"
    if len(frame) > MAX_FRAME:
        return None
    hx = hexdump(frame)
    if task == "extract":
        spec = extract_spec(d, rng)
        keys = list(spec)
        return {"task": "extract", "protocol": d.protocol, "kind": d.kind,
                "prompt": extract_prompt(hx, keys, note), "answer": json.dumps(spec),
                "expected": spec}
    prompt = (f"Below is a hex dump of one Ethernet frame captured on a Linux host{note}.\n\n{hx}\n\n"
              + rng.choice(["Explain this frame layer by layer.",
                            "Walk through every protocol layer in this frame and say what it is doing.",
                            "What is in this packet? Decode each header."]))
    return {"task": "explain", "protocol": d.protocol, "kind": d.kind, "prompt": prompt,
            "answer": explain_answer(d)}
