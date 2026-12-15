import struct

from qwen_forge.evaluate import norm, parse_json, pass_at_k
from qwen_forge.packets import parse_dns, parse_http, parse_l2_l4, parse_mqtt, parse_tls, split_mqtt
from qwen_forge.protocol_data import hexdump
from qwen_forge.rag import augment, retrieve


def ipv4_udp(payload: bytes, sport=40000, dport=53) -> bytes:
    eth = b"\x00" * 12 + b"\x08\x00"
    udp = struct.pack("!HHHH", sport, dport, 8 + len(payload), 0) + payload
    ip = struct.pack("!BBHHHBBH4s4s", 0x45, 0, 20 + len(udp), 0x1234, 0x4000, 64, 17, 0,
                     bytes([10, 0, 0, 1]), bytes([1, 1, 1, 1]))
    return eth + ip + udp


def test_l2_l4_udp():
    info, payload, flow = parse_l2_l4(ipv4_udp(b"abc"))
    assert info["transport"] == "UDP" and info["dst_port"] == 53 and info["ttl"] == 64
    assert info["src_ip"] == "10.0.0.1" and info["dont_fragment"]
    assert payload == b"abc"


def test_dns_query():
    q = struct.pack("!HHHHHH", 0xBEEF, 0x0100, 1, 0, 0, 0)
    q += b"\x03www\x07example\x03com\x00" + struct.pack("!HH", 28, 1)
    kind, f = parse_dns(q)
    assert kind == "query" and f["qname"] == "www.example.com" and f["qtype"] == "AAAA"
    assert f["transaction_id"] == "0xbeef" and f["rd"] and not f["edns"]


def test_dns_response_with_compression():
    hdr = struct.pack("!HHHHHH", 1, 0x8180, 1, 1, 0, 0)
    question = b"\x07example\x03com\x00" + struct.pack("!HH", 1, 1)
    answer = b"\xc0\x0c" + struct.pack("!HHIH", 1, 1, 300, 4) + bytes([93, 184, 216, 34])
    kind, f = parse_dns(hdr + question + answer)
    assert kind == "response" and f["rcode"] == "NOERROR" and f["ra"]
    assert f["answers"] == [{"name": "example.com", "type": "A", "ttl": 300, "data": "93.184.216.34"}]


def test_http_request_and_response():
    kind, f = parse_http(b"POST /api/v1?x=1 HTTP/1.1\r\nHost: h:8080\r\nContent-Length: 2\r\n\r\nhi")
    assert kind == "request" and f["path"] == "/api/v1" and f["query"] == "x=1" and f["content_length"] == 2
    kind, f = parse_http(b"HTTP/1.1 301 Moved Permanently\r\nLocation: /new\r\n\r\n")
    assert kind == "response" and f["status_code"] == 301 and f["location"] == "/new"


def test_mqtt_publish_qos1_and_split():
    topic = b"home/temp"
    body = struct.pack("!H", len(topic)) + topic + struct.pack("!H", 7) + b"21.5"
    pkt = bytes([0x33, len(body)]) + body
    ping = b"\xc0\x00"
    parts = split_mqtt(pkt + ping)
    assert len(parts) == 2
    name, f = parse_mqtt(parts[0], v5=False)
    assert name == "PUBLISH" and f["qos"] == 1 and f["retain"] and f["packet_id"] == 7
    assert f["topic"] == "home/temp" and f["payload"] == "21.5"
    assert parse_mqtt(parts[1], False)[0] == "PINGREQ"


def test_mqtt_connect_v5():
    cid = b"dev-1"
    var = struct.pack("!H", 4) + b"MQTT" + bytes([5, 0x02]) + struct.pack("!H", 60) + b"\x00"
    payload = struct.pack("!H", len(cid)) + cid
    pkt = bytes([0x10, len(var) + len(payload)]) + var + payload
    name, f = parse_mqtt(pkt, v5=True)
    assert f["mqtt_version"] == "5.0" and f["client_id"] == "dev-1" and f["keep_alive"] == 60
    assert f["clean_session"] and not f["username_flag"]


def test_tls_client_hello():
    sni = b"example.org"
    sni_ext = struct.pack("!HHHBH", 0, len(sni) + 5, len(sni) + 3, 0, len(sni)) + sni
    alpn_list = b"\x02h2\x08http/1.1"
    alpn_ext = struct.pack("!HHH", 16, len(alpn_list) + 2, len(alpn_list)) + alpn_list
    sv_ext = struct.pack("!HHB", 43, 5, 4) + struct.pack("!HH", 0x0304, 0x0303)
    exts = sni_ext + alpn_ext + sv_ext
    body = struct.pack("!H", 0x0303) + b"\x00" * 32 + b"\x00" + struct.pack("!HHH", 4, 0x1301, 0xC02F)
    body += b"\x01\x00" + struct.pack("!H", len(exts)) + exts
    hs = b"\x01" + len(body).to_bytes(3, "big") + body
    rec = b"\x16\x03\x01" + struct.pack("!H", len(hs)) + hs
    kind, f = parse_tls(rec)
    assert kind == "ClientHello" and f["sni"] == "example.org" and f["alpn"] == ["h2", "http/1.1"]
    assert f["supported_versions"] == ["TLS 1.3", "TLS 1.2"]
    assert f["cipher_suites"] == ["TLS_AES_128_GCM_SHA256", "TLS_ECDHE_RSA_WITH_AES_128_GCM_SHA256"]


def test_hexdump_format():
    h = hexdump(bytes(range(20)))
    assert h.splitlines()[1] == "0010  10 11 12 13"


def test_scoring_helpers():
    assert parse_json('Sure:\n```json\n{"a": 1, "b": "X"}\n```') == {"a": 1, "b": "X"}
    assert parse_json("no json") is None
    assert norm("GET ") == norm("get") and norm(5.0) == 5
    assert abs(pass_at_k(10, 3, 1) - 0.3) < 1e-9
    assert pass_at_k(10, 0, 5) == 0.0 and pass_at_k(10, 8, 5) == 1.0


def test_rag_retrieves_matching_protocol():
    titles = [t for t, _ in retrieve("keys: packet_type, topic, qos, retain, payload")]
    assert any("MQTT" in t for t in titles)
    assert augment("0000  00 11\n\nkeys: sni, alpn").startswith("Reference notes:")
