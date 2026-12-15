
from __future__ import annotations

import ipaddress
import struct
from dataclasses import dataclass, field

TCP_FLAG_NAMES = [(0x01, "FIN"), (0x02, "SYN"), (0x04, "RST"), (0x08, "PSH"), (0x10, "ACK"),
                  (0x20, "URG"), (0x40, "ECE"), (0x80, "CWR")]

DNS_TYPES = {1: "A", 2: "NS", 5: "CNAME", 6: "SOA", 12: "PTR", 15: "MX", 16: "TXT", 28: "AAAA",
             33: "SRV", 41: "OPT", 43: "DS", 46: "RRSIG", 47: "NSEC", 48: "DNSKEY", 50: "NSEC3",
             65: "HTTPS", 257: "CAA"}
DNS_RCODES = {0: "NOERROR", 1: "FORMERR", 2: "SERVFAIL", 3: "NXDOMAIN", 4: "NOTIMP", 5: "REFUSED"}

MQTT_TYPES = {1: "CONNECT", 2: "CONNACK", 3: "PUBLISH", 4: "PUBACK", 5: "PUBREC", 6: "PUBREL",
              7: "PUBCOMP", 8: "SUBSCRIBE", 9: "SUBACK", 10: "UNSUBSCRIBE", 11: "UNSUBACK",
              12: "PINGREQ", 13: "PINGRESP", 14: "DISCONNECT", 15: "AUTH"}

TLS_VERSIONS = {0x0300: "SSL 3.0", 0x0301: "TLS 1.0", 0x0302: "TLS 1.1", 0x0303: "TLS 1.2",
                0x0304: "TLS 1.3"}
CIPHERS = {
    0x1301: "TLS_AES_128_GCM_SHA256", 0x1302: "TLS_AES_256_GCM_SHA384",
    0x1303: "TLS_CHACHA20_POLY1305_SHA256",
    0xC02B: "TLS_ECDHE_ECDSA_WITH_AES_128_GCM_SHA256", 0xC02C: "TLS_ECDHE_ECDSA_WITH_AES_256_GCM_SHA384",
    0xC02F: "TLS_ECDHE_RSA_WITH_AES_128_GCM_SHA256", 0xC030: "TLS_ECDHE_RSA_WITH_AES_256_GCM_SHA384",
    0xCCA8: "TLS_ECDHE_RSA_WITH_CHACHA20_POLY1305_SHA256",
    0xCCA9: "TLS_ECDHE_ECDSA_WITH_CHACHA20_POLY1305_SHA256",
    0xCCAA: "TLS_DHE_RSA_WITH_CHACHA20_POLY1305_SHA256",
    0x009E: "TLS_DHE_RSA_WITH_AES_128_GCM_SHA256", 0x009F: "TLS_DHE_RSA_WITH_AES_256_GCM_SHA384",
    0xC023: "TLS_ECDHE_ECDSA_WITH_AES_128_CBC_SHA256", 0xC024: "TLS_ECDHE_ECDSA_WITH_AES_256_CBC_SHA384",
    0xC027: "TLS_ECDHE_RSA_WITH_AES_128_CBC_SHA256", 0xC028: "TLS_ECDHE_RSA_WITH_AES_256_CBC_SHA384",
    0xC009: "TLS_ECDHE_ECDSA_WITH_AES_128_CBC_SHA", 0xC00A: "TLS_ECDHE_ECDSA_WITH_AES_256_CBC_SHA",
    0xC013: "TLS_ECDHE_RSA_WITH_AES_128_CBC_SHA", 0xC014: "TLS_ECDHE_RSA_WITH_AES_256_CBC_SHA",
    0x009C: "TLS_RSA_WITH_AES_128_GCM_SHA256", 0x009D: "TLS_RSA_WITH_AES_256_GCM_SHA384",
    0x003C: "TLS_RSA_WITH_AES_128_CBC_SHA256", 0x003D: "TLS_RSA_WITH_AES_256_CBC_SHA256",
    0x002F: "TLS_RSA_WITH_AES_128_CBC_SHA", 0x0035: "TLS_RSA_WITH_AES_256_CBC_SHA",
    0x0067: "TLS_DHE_RSA_WITH_AES_128_CBC_SHA256", 0x006B: "TLS_DHE_RSA_WITH_AES_256_CBC_SHA256",
    0x00FF: "TLS_EMPTY_RENEGOTIATION_INFO_SCSV",
}
GROUPS = {0x0017: "secp256r1", 0x0018: "secp384r1", 0x0019: "secp521r1", 0x001D: "x25519",
          0x001E: "x448", 0x0100: "ffdhe2048", 0x0101: "ffdhe3072", 0x0102: "ffdhe4096",
          0x0103: "ffdhe6144", 0x0104: "ffdhe8192", 0x11EC: "X25519MLKEM768"}


@dataclass
class Decoded:
    protocol: str
    kind: str
    flow: tuple
    l3l4: dict
    fields: dict
    notes: list = field(default_factory=list)


def parse_l2_l4(frame: bytes):
    if len(frame) < 14:
        return None
    ethertype = struct.unpack("!H", frame[12:14])[0]
    if ethertype != 0x0800:
        return None
    ip = frame[14:]
    ihl = (ip[0] & 0x0F) * 4
    total_len, ident = struct.unpack("!HH", ip[2:6])
    ttl, proto = ip[8], ip[9]
    src = str(ipaddress.IPv4Address(ip[12:16]))
    dst = str(ipaddress.IPv4Address(ip[16:20]))
    l4 = ip[ihl:total_len]
    info = {"ip_version": ip[0] >> 4, "ip_header_len": ihl, "ip_total_length": total_len,
            "ttl": ttl, "src_ip": src, "dst_ip": dst, "ip_id": ident,
            "dont_fragment": bool(struct.unpack("!H", ip[6:8])[0] & 0x4000)}
    if proto == 6:
        sport, dport, seq, ack = struct.unpack("!HHII", l4[:12])
        off = (l4[12] >> 4) * 4
        flags = l4[13]
        win = struct.unpack("!H", l4[14:16])[0]
        info.update({"transport": "TCP", "src_port": sport, "dst_port": dport, "seq": seq,
                     "ack": ack, "tcp_header_len": off, "window": win,
                     "tcp_flags": [n for b, n in TCP_FLAG_NAMES if flags & b]})
        payload = l4[off:]
    elif proto == 17:
        sport, dport, ulen = struct.unpack("!HHH", l4[:6])
        info.update({"transport": "UDP", "src_port": sport, "dst_port": dport, "udp_length": ulen})
        payload = l4[8:]
    else:
        return None
    info["payload_len"] = len(payload)
    a = (info["src_ip"], info["src_port"])
    b = (info["dst_ip"], info["dst_port"])
    flow = (info["transport"],) + (a + b if a < b else b + a)
    return info, payload, flow


HTTP_METHODS = ("GET", "POST", "PUT", "DELETE", "HEAD", "PATCH", "OPTIONS")


def parse_http(payload: bytes):
    try:
        head = payload.split(b"\r\n\r\n", 1)[0].decode("ascii")
    except UnicodeDecodeError:
        return None
    lines = head.split("\r\n")
    first = lines[0].split(" ")
    headers = {}
    for ln in lines[1:]:
        if ":" in ln:
            k, v = ln.split(":", 1)
            headers[k.strip().lower()] = v.strip()
    body_len = len(payload) - len(head) - 4 if b"\r\n\r\n" in payload else 0
    if first[0] in HTTP_METHODS and len(first) == 3:
        f = {"method": first[0], "target": first[1], "version": first[2],
             "host": headers.get("host"), "user_agent": headers.get("user-agent"),
             "content_type": headers.get("content-type"),
             "content_length": int(headers["content-length"]) if "content-length" in headers else None,
             "has_authorization": "authorization" in headers,
             "header_count": len(headers)}
        if "?" in first[1]:
            f["path"], f["query"] = first[1].split("?", 1)
        else:
            f["path"], f["query"] = first[1], None
        return "request", f
    if first[0].startswith("HTTP/1.") and len(first) >= 2 and first[1].isdigit():
        return "response", {"version": first[0], "status_code": int(first[1]),
                            "reason": " ".join(first[2:]),
                            "content_type": headers.get("content-type"),
                            "content_length": int(headers["content-length"]) if "content-length" in headers else None,
                            "location": headers.get("location"),
                            "server": headers.get("server"),
                            "body_bytes_in_segment": body_len}
    return None


def _dns_name(msg: bytes, off: int, depth=0):
    labels = []
    jumped_end = None
    while True:
        ln = msg[off]
        if ln == 0:
            off += 1
            break
        if ln & 0xC0 == 0xC0:
            ptr = struct.unpack("!H", msg[off:off + 2])[0] & 0x3FFF
            if jumped_end is None:
                jumped_end = off + 2
            if depth > 20:
                raise ValueError("pointer loop")
            name, _ = _dns_name(msg, ptr, depth + 1)
            labels.append(name)
            off = jumped_end
            return ".".join(x for x in labels if x), off
        labels.append(msg[off + 1:off + 1 + ln].decode("ascii", "replace"))
        off += 1 + ln
    return ".".join(labels), (jumped_end or off)


def parse_dns(payload: bytes):
    if len(payload) < 12:
        return None
    tid, flags, qd, an, ns, ar = struct.unpack("!HHHHHH", payload[:12])
    if qd != 1:
        return None
    qname, off = _dns_name(payload, 12)
    qtype, qclass = struct.unpack("!HH", payload[off:off + 4])
    off += 4
    is_resp = bool(flags & 0x8000)
    f = {"transaction_id": f"0x{tid:04x}", "qr": "response" if is_resp else "query",
         "opcode": (flags >> 11) & 0xF, "rd": bool(flags & 0x0100), "ra": bool(flags & 0x0080),
         "aa": bool(flags & 0x0400), "tc": bool(flags & 0x0200),
         "rcode": DNS_RCODES.get(flags & 0xF, str(flags & 0xF)),
         "qname": qname, "qtype": DNS_TYPES.get(qtype, str(qtype)), "qclass": "IN" if qclass == 1 else str(qclass),
         "qdcount": qd, "ancount": an, "nscount": ns, "arcount": ar}
    answers = []
    edns = False
    try:
        for i in range(an + ns + ar):
            name, off = _dns_name(payload, off)
            rtype, rclass, ttl, rdlen = struct.unpack("!HHIH", payload[off:off + 10])
            off += 10
            rdata = payload[off:off + rdlen]
            if rtype == 41:
                edns = True
            if i < an:
                t = DNS_TYPES.get(rtype, str(rtype))
                if rtype == 1 and rdlen == 4:
                    val = str(ipaddress.IPv4Address(rdata))
                elif rtype == 28 and rdlen == 16:
                    val = str(ipaddress.IPv6Address(rdata))
                elif rtype in (2, 5, 12):
                    val = _dns_name(payload, off)[0]
                elif rtype == 15:
                    val = f"{struct.unpack('!H', rdata[:2])[0]} {_dns_name(payload, off + 2)[0]}"
                else:
                    val = None
                answers.append({"name": name, "type": t, "ttl": ttl, "data": val})
            off += rdlen
    except Exception:
        answers = answers
    f["edns"] = edns
    f["answers"] = answers
    return f["qr"], f


def _varint(b: bytes, off: int):
    mult, val = 1, 0
    for _ in range(4):
        byte = b[off]
        off += 1
        val += (byte & 0x7F) * mult
        if not byte & 0x80:
            return val, off
        mult *= 128
    raise ValueError("bad varint")


def _mqtt_str(b, off):
    n = struct.unpack("!H", b[off:off + 2])[0]
    return b[off + 2:off + 2 + n].decode("utf-8", "replace"), off + 2 + n


def split_mqtt(payload: bytes):
    out, off = [], 0
    while off < len(payload):
        t = payload[off]
        rl, o2 = _varint(payload, off + 1)
        out.append(payload[off:o2 + rl])
        off = o2 + rl
    if off != len(payload):
        raise ValueError("truncated")
    return out


def parse_mqtt(pkt: bytes, v5: bool):
    ptype = pkt[0] >> 4
    flags = pkt[0] & 0x0F
    rl, off = _varint(pkt, 1)
    name = MQTT_TYPES.get(ptype)
    if name is None:
        return None
    f = {"packet_type": name, "remaining_length": rl}
    if ptype == 1:
        proto, off = _mqtt_str(pkt, off)
        level = pkt[off]
        cflags = pkt[off + 1]
        keep = struct.unpack("!H", pkt[off + 2:off + 4])[0]
        off += 4
        if level == 5:
            plen, off = _varint(pkt, off)
            off += plen
        cid, off = _mqtt_str(pkt, off)
        f.update({"protocol_name": proto, "protocol_level": level,
                  "mqtt_version": {3: "3.1", 4: "3.1.1", 5: "5.0"}.get(level, str(level)),
                  "clean_session": bool(cflags & 0x02), "will_flag": bool(cflags & 0x04),
                  "will_qos": (cflags >> 3) & 0x3, "will_retain": bool(cflags & 0x20),
                  "username_flag": bool(cflags & 0x80), "password_flag": bool(cflags & 0x40),
                  "keep_alive": keep, "client_id": cid})
        if cflags & 0x04:
            if level == 5:
                plen, off = _varint(pkt, off)
                off += plen
            f["will_topic"], off = _mqtt_str(pkt, off)
            _, off = _mqtt_str(pkt, off)
        if cflags & 0x80:
            f["username"], off = _mqtt_str(pkt, off)
    elif ptype == 2:
        f.update({"session_present": bool(pkt[off] & 1),
                  ("reason_code" if v5 else "return_code"): pkt[off + 1]})
    elif ptype == 3:
        qos = (flags >> 1) & 3
        topic, off = _mqtt_str(pkt, off)
        f.update({"dup": bool(flags & 8), "qos": qos, "retain": bool(flags & 1), "topic": topic})
        if qos:
            f["packet_id"] = struct.unpack("!H", pkt[off:off + 2])[0]
            off += 2
        if v5:
            plen, off = _varint(pkt, off)
            off += plen
        f["payload"] = pkt[off:].decode("utf-8", "replace")
    elif ptype in (4, 5, 6, 7, 11):
        f["packet_id"] = struct.unpack("!H", pkt[off:off + 2])[0]
    elif ptype in (8, 10):
        f["packet_id"] = struct.unpack("!H", pkt[off:off + 2])[0]
        off += 2
        if v5:
            plen, off = _varint(pkt, off)
            off += plen
        filters = []
        while off < len(pkt):
            t, off = _mqtt_str(pkt, off)
            if ptype == 8:
                filters.append({"filter": t, "qos": pkt[off] & 3})
                off += 1
            else:
                filters.append({"filter": t})
        f["topic_filters"] = filters
    elif ptype == 9:
        f["packet_id"] = struct.unpack("!H", pkt[off:off + 2])[0]
        off += 2
        if v5:
            plen, off = _varint(pkt, off)
            off += plen
        f["granted"] = list(pkt[off:])
    return name, f


def parse_tls(payload: bytes):
    if len(payload) < 9 or payload[0] != 0x16:
        return None
    rec_ver = struct.unpack("!H", payload[1:3])[0]
    rec_len = struct.unpack("!H", payload[3:5])[0]
    hs_type = payload[5]
    if hs_type not in (1, 2):
        return None
    hs_len = int.from_bytes(payload[6:9], "big")
    if 9 + hs_len > len(payload):
        return None
    body = payload[9:9 + hs_len]
    legacy = struct.unpack("!H", body[0:2])[0]
    off = 2 + 32
    sid_len = body[off]
    off += 1 + sid_len
    f = {"record_version": TLS_VERSIONS.get(rec_ver, hex(rec_ver)), "record_length": rec_len,
         "handshake_length": hs_len, "legacy_version": TLS_VERSIONS.get(legacy, hex(legacy)),
         "session_id_length": sid_len}
    if hs_type == 1:
        cs_len = struct.unpack("!H", body[off:off + 2])[0]
        suites = [struct.unpack("!H", body[off + 2 + i:off + 4 + i])[0] for i in range(0, cs_len, 2)]
        off += 2 + cs_len
        comp_len = body[off]
        off += 1 + comp_len
        f["cipher_suite_count"] = len(suites)
        f["cipher_suites"] = [CIPHERS.get(s, f"0x{s:04x}") for s in suites]
    else:
        cs = struct.unpack("!H", body[off:off + 2])[0]
        off += 3
        f["cipher_suite"] = CIPHERS.get(cs, f"0x{cs:04x}")
    ext_names = []
    if off + 2 <= len(body):
        ext_total = struct.unpack("!H", body[off:off + 2])[0]
        off += 2
        end = off + ext_total
        while off + 4 <= end:
            et, el = struct.unpack("!HH", body[off:off + 4])
            ed = body[off + 4:off + 4 + el]
            off += 4 + el
            ext_names.append(et)
            if et == 0 and hs_type == 1:
                nl = struct.unpack("!H", ed[3:5])[0]
                f["sni"] = ed[5:5 + nl].decode("ascii", "replace")
            elif et == 16:
                protos, i = [], 2
                while i < len(ed):
                    n = ed[i]
                    protos.append(ed[i + 1:i + 1 + n].decode("ascii", "replace"))
                    i += 1 + n
                f["alpn"] = protos
            elif et == 43:
                if hs_type == 1:
                    n = ed[0]
                    f["supported_versions"] = [TLS_VERSIONS.get(struct.unpack("!H", ed[1 + i:3 + i])[0], "GREASE/other")
                                               for i in range(0, n, 2)]
                else:
                    f["selected_version"] = TLS_VERSIONS.get(struct.unpack("!H", ed[:2])[0])
            elif et == 10 and hs_type == 1:
                n = struct.unpack("!H", ed[:2])[0]
                f["supported_groups"] = [GROUPS.get(struct.unpack("!H", ed[2 + i:4 + i])[0],
                                                    f"0x{struct.unpack('!H', ed[2 + i:4 + i])[0]:04x}")
                                         for i in range(0, n, 2)]
            elif et == 51 and hs_type == 2 and len(ed) >= 2:
                g = struct.unpack("!H", ed[:2])[0]
                f["key_share_group"] = GROUPS.get(g, f"0x{g:04x}")
    f["extension_count"] = len(ext_names)
    if hs_type == 2:
        f["negotiated_version"] = f.get("selected_version") or f["legacy_version"]
    return ("ClientHello" if hs_type == 1 else "ServerHello"), f


def decode_pcap(path: str, protocol: str) -> list[tuple[bytes, Decoded]]:
    from scapy.utils import RawPcapReader
    out = []
    v5_flows = set()
    for raw, _meta in RawPcapReader(path):
        res = parse_l2_l4(bytes(raw))
        if res is None:
            continue
        info, payload, flow = res
        if not payload:
            continue
        try:
            if protocol == "http":
                r = parse_http(payload)
                if r:
                    out.append((bytes(raw), Decoded("http", r[0], flow, info, r[1])))
            elif protocol == "dns":
                r = parse_dns(payload)
                if r:
                    out.append((bytes(raw), Decoded("dns", r[0], flow + (r[1]["transaction_id"],), info, r[1])))
            elif protocol == "mqtt":
                pkts = split_mqtt(payload)
                if pkts and pkts[0][0] >> 4 == 1 and len(pkts[0]) > 9:
                    if pkts[0][8] == 5 or (len(pkts[0]) > 8 and b"MQTT\x05" in pkts[0][:10]):
                        v5_flows.add(flow)
                if len(pkts) == 1:
                    r = parse_mqtt(pkts[0], flow in v5_flows)
                    if r:
                        out.append((bytes(raw), Decoded("mqtt", r[0], flow, info, r[1])))
            elif protocol == "tls":
                r = parse_tls(payload)
                if r:
                    out.append((bytes(raw), Decoded("tls", r[0], flow, info, r[1])))
        except Exception as e:
            continue
    return out
