
from __future__ import annotations

import math
import re
from collections import Counter

NOTES = [
    ("Ethernet II (IEEE 802.3)", "Ethernet II frame header is 14 bytes: destination MAC (6 bytes), source MAC (6 bytes), EtherType (2 bytes). EtherType 0x0800 means IPv4, 0x86dd IPv6, 0x0806 ARP. On the Linux loopback interface both MAC addresses are all zeros."),
    ("IPv4 header (RFC 791)", "IPv4 header starts right after Ethernet at frame offset 14. Byte 0: version (high 4 bits, 4) and IHL (low 4 bits, header length in 32-bit words, usually 5 = 20 bytes). Byte 1: DSCP/ECN. Bytes 2-3: total length. Bytes 4-5: identification. Bytes 6-7: flags (0x4000 = Don't Fragment) and fragment offset. Byte 8: TTL. Byte 9: protocol (6 = TCP, 17 = UDP, 1 = ICMP). Bytes 10-11: header checksum. Bytes 12-15: source address. Bytes 16-19: destination address."),
    ("TCP header (RFC 9293)", "TCP header: source port (2 bytes), destination port (2), sequence number (4), acknowledgment number (4), data offset (high 4 bits of byte 12, header length in 32-bit words; 8 means 32 bytes with options), flags byte 13 (CWR 0x80, ECE 0x40, URG 0x20, ACK 0x10, PSH 0x08, RST 0x04, SYN 0x02, FIN 0x01), window (2), checksum (2), urgent pointer (2), then options. With a 20-byte IPv4 header the TCP header starts at frame offset 34; payload begins at 34 + data offset."),
    ("UDP header (RFC 768)", "UDP header is 8 bytes: source port, destination port, length (header plus data), checksum. With a 20-byte IPv4 header it starts at frame offset 34 and the payload at offset 42. DNS uses UDP port 53."),
    ("DNS message header (RFC 1035 section 4.1.1)", "DNS header is 12 bytes: ID (2 bytes, transaction id), flags (2 bytes), QDCOUNT, ANCOUNT, NSCOUNT, ARCOUNT (2 bytes each). Flags: QR bit 0x8000 (0 query, 1 response), opcode bits 0x7800, AA 0x0400, TC 0x0200, RD 0x0100 (recursion desired), RA 0x0080 (recursion available), RCODE low 4 bits (0 NOERROR, 2 SERVFAIL, 3 NXDOMAIN, 5 REFUSED)."),
    ("DNS question and names (RFC 1035 sections 3.1, 4.1.2, 4.1.4)", "A DNS question is QNAME, QTYPE (2 bytes), QCLASS (2 bytes, 1 = IN). Names are a sequence of labels, each a length byte followed by that many ASCII bytes, ending with a zero byte. A byte with the top two bits set (0xC0) starts a 2-byte compression pointer to an earlier offset in the message. Common QTYPE values: 1 A, 2 NS, 5 CNAME, 6 SOA, 15 MX, 16 TXT, 28 AAAA, 257 CAA, 41 OPT."),
    ("DNS resource records and EDNS (RFC 1035 4.1.3, RFC 6891)", "A resource record is NAME, TYPE (2), CLASS (2), TTL (4), RDLENGTH (2), RDATA. An A record has 4 bytes of IPv4 address, AAAA has 16 bytes, MX has a 2-byte preference then a name. An OPT pseudo-record (type 41) in the additional section signals EDNS(0); its CLASS field carries the UDP payload size."),
    ("HTTP/1.1 message syntax (RFC 9112)", "An HTTP/1.1 request starts with a request line: method SP request-target SP HTTP-version CRLF, for example GET /path?x=1 HTTP/1.1. A response starts with a status line: HTTP-version SP status-code SP reason-phrase CRLF. Header fields follow as name: value lines, ended by an empty line (CRLF CRLF). The request-target path and query are split at the first '?'. Content-Length gives the body size in bytes."),
    ("HTTP semantics (RFC 9110)", "Methods: GET, HEAD, POST, PUT, DELETE, PATCH, OPTIONS. Status classes: 2xx success (200 OK, 201 Created, 204 No Content), 3xx redirection (301 Moved Permanently with a Location header), 4xx client error (404 Not Found), 5xx server error (500 Internal Server Error). The Host header names the target host and port."),
    ("MQTT fixed header (MQTT 3.1.1 section 2.2, MQTT 5.0 section 2.1)", "Every MQTT control packet starts with a fixed header: byte 0 high nibble is the packet type (1 CONNECT, 2 CONNACK, 3 PUBLISH, 4 PUBACK, 5 PUBREC, 6 PUBREL, 7 PUBCOMP, 8 SUBSCRIBE, 9 SUBACK, 10 UNSUBSCRIBE, 11 UNSUBACK, 12 PINGREQ, 13 PINGRESP, 14 DISCONNECT), low nibble holds flags. Then the Remaining Length as a variable byte integer: 7 bits per byte, least significant first, high bit means another byte follows. MQTT normally uses TCP port 1883."),
    ("MQTT CONNECT (MQTT 3.1.1 section 3.1, MQTT 5.0 section 3.1)", "CONNECT variable header: protocol name as a 2-byte length plus 'MQTT', protocol level byte (4 = 3.1.1, 5 = 5.0), connect flags byte (0x02 clean session, 0x04 will flag, 0x18 will QoS, 0x20 will retain, 0x40 password, 0x80 username), keep alive (2 bytes, seconds). In MQTT 5 a properties block (variable byte integer length, then properties) follows. The payload starts with the client identifier as a length-prefixed UTF-8 string, then will topic/message, username, password if their flags are set."),
    ("MQTT PUBLISH and acknowledgements (MQTT 3.1.1 sections 3.3-3.7)", "PUBLISH flags in byte 0 low nibble: DUP 0x08, QoS bits 0x06 (value >> 1), RETAIN 0x01. Variable header: topic name (2-byte length + UTF-8), then a 2-byte packet identifier only if QoS > 0; in MQTT 5 a properties block follows. The rest is the application payload. QoS 1 is acknowledged with PUBACK; QoS 2 uses PUBREC, PUBREL, PUBCOMP, each carrying the 2-byte packet identifier."),
    ("MQTT SUBSCRIBE, SUBACK, CONNACK (MQTT 3.1.1 sections 3.2, 3.8, 3.9)", "SUBSCRIBE (byte 0 = 0x82) has a 2-byte packet identifier, then a list of topic filters, each a length-prefixed string followed by a requested QoS byte. SUBACK returns the packet identifier and one granted QoS byte per filter. CONNACK has a session-present flag byte and a return code (3.1.1) or reason code (5.0); 0 means the connection was accepted. Wildcards: '+' matches one level, '#' all remaining levels."),
    ("TLS record and handshake headers (RFC 8446 sections 5.1, 4)", "A TLS record header is 5 bytes: content type (22 = handshake, 23 = application data, 21 = alert), legacy record version (0x0301 TLS 1.0 or 0x0303 TLS 1.2), length (2 bytes). A handshake message then starts with a type byte (1 ClientHello, 2 ServerHello) and a 3-byte length."),
    ("TLS ClientHello (RFC 8446 section 4.1.2)", "ClientHello body: legacy_version (2 bytes, 0x0303), random (32 bytes), legacy_session_id (1-byte length + bytes), cipher_suites (2-byte length, then 2 bytes per suite), legacy_compression_methods (1-byte length + bytes), extensions (2-byte total length, then each extension as type (2), length (2), data). TLS 1.3 suites are 0x1301 TLS_AES_128_GCM_SHA256, 0x1302 TLS_AES_256_GCM_SHA384, 0x1303 TLS_CHACHA20_POLY1305_SHA256; 0xc02f is TLS_ECDHE_RSA_WITH_AES_128_GCM_SHA256, 0xc030 TLS_ECDHE_RSA_WITH_AES_256_GCM_SHA384, 0x00ff the renegotiation SCSV."),
    ("TLS extensions (RFC 6066, RFC 7301, RFC 8446 section 4.2)", "Extension type 0 server_name (SNI): list length, name type 0, 2-byte name length, host name. Type 16 ALPN: 2-byte list length then length-prefixed protocol names such as h2 and http/1.1. Type 10 supported_groups: 2-byte length then 2-byte group ids (0x001d x25519, 0x0017 secp256r1, 0x0018 secp384r1). Type 43 supported_versions: in ClientHello a 1-byte length then versions (0x0304 TLS 1.3, 0x0303 TLS 1.2); in ServerHello the single selected version. Type 51 key_share carries the key exchange group and public key."),
    ("TLS ServerHello (RFC 8446 section 4.1.3)", "ServerHello body: legacy_version (0x0303), random (32 bytes), legacy_session_id_echo, the single selected cipher_suite (2 bytes), legacy_compression_method (1 byte, 0), extensions. If a supported_versions extension is present, its value is the negotiated version (0x0304 means TLS 1.3); otherwise the negotiated version is legacy_version (TLS 1.2)."),
]

_TOKEN = re.compile(r"[a-z0-9_]+")


def _tok(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


class BM25:
    def __init__(self, docs: list[str], k1: float = 1.4, b: float = 0.75):
        self.docs = [_tok(d) for d in docs]
        self.k1, self.b = k1, b
        self.avg = sum(len(d) for d in self.docs) / len(self.docs)
        df = Counter(t for d in self.docs for t in set(d))
        n = len(self.docs)
        self.idf = {t: math.log(1 + (n - c + 0.5) / (c + 0.5)) for t, c in df.items()}
        self.tf = [Counter(d) for d in self.docs]

    def scores(self, query: str) -> list[float]:
        q = _tok(query)
        out = []
        for tf, d in zip(self.tf, self.docs):
            s = 0.0
            for t in q:
                if t in tf:
                    f = tf[t]
                    s += self.idf[t] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * len(d) / self.avg))
            out.append(s)
        return out


_INDEX = BM25([f"{t} {body}" for t, body in NOTES])


def retrieve(query: str, k: int = 3) -> list[tuple[str, str]]:
    s = _INDEX.scores(query)
    order = sorted(range(len(NOTES)), key=lambda i: -s[i])[:k]
    return [NOTES[i] for i in order]


def augment(prompt: str, k: int = 3) -> str:
    query = "\n".join(l for l in prompt.splitlines() if not re.match(r"^[0-9a-f]{4}  ", l))
    notes = retrieve(query, k)
    ref = "\n\n".join(f"[{t}]\n{b}" for t, b in notes)
    return f"Reference notes:\n\n{ref}\n\n---\n\n{prompt}"
