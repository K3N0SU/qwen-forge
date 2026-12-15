
import http.server
import os
import random
import socket
import ssl
import string
import subprocess
import sys
import threading
import time

DOMAINS = [
    "example.com", "wikipedia.org", "github.com", "python.org", "mozilla.org", "debian.org",
    "ubuntu.com", "kernel.org", "apache.org", "gnu.org", "openssl.org", "cloudflare.com",
    "google.com", "microsoft.com", "apple.com", "amazon.com", "netflix.com", "reddit.com",
    "stackoverflow.com", "ietf.org", "iana.org", "w3.org", "rust-lang.org", "golang.org",
    "nodejs.org", "npmjs.com", "pypi.org", "docker.com", "kubernetes.io", "archlinux.org",
    "fedoraproject.org", "eclipse.org", "openjdk.org", "gradle.org", "spring.io",
    "wireshark.org", "tcpdump.org", "mosquitto.org", "mqtt.org", "letsencrypt.org",
    "bbc.co.uk", "nasa.gov", "mit.edu", "stanford.edu", "cam.ac.uk", "europa.eu",
    "yahoo.com", "bing.com", "duckduckgo.com", "twitch.tv", "spotify.com", "zoom.us",
]
WORDS = ["alpha", "beta", "sensor", "kitchen", "garage", "temp", "status", "orders", "users",
         "api", "v1", "v2", "data", "metrics", "lamp", "door", "fleet", "truck", "hall",
         "upload", "items", "cart", "login", "health", "config", "logs", "events", "node7"]
RESOLVERS = ["1.1.1.1", "8.8.8.8", "9.9.9.9", "8.8.4.4", "1.0.0.1"]


def run(cmd, **kw):
    try:
        subprocess.run(cmd, timeout=8, **kw)
    except subprocess.TimeoutExpired:
        print("timeout", cmd[:2], file=sys.stderr)


def rword(rng, n=1, sep="/"):
    return sep.join(rng.choice(WORDS) for _ in range(n))


def rstr(rng, n):
    return "".join(rng.choice(string.ascii_lowercase + string.digits) for _ in range(n))


class Handler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def _reply(self):
        length = int(self.headers.get("Content-Length") or 0)
        if length:
            self.rfile.read(length)
        p = self.path
        code = 200
        if "missing" in p:
            code = 404
        elif "old" in p:
            code = 301
        elif "broken" in p:
            code = 500
        elif self.command == "POST":
            code = 201
        elif self.command == "DELETE":
            code = 204
        body = b"" if code in (204, 301) or self.command == "HEAD" else (
            ('{"ok": %s, "path": "%s"}' % ("true" if code < 400 else "false", p)).encode())
        self.send_response(code)
        if code == 301:
            self.send_header("Location", "/new" + p)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(0 if code in (204,) else len(body)))
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    do_GET = do_POST = do_PUT = do_DELETE = do_HEAD = do_PATCH = do_OPTIONS = _reply

    def log_message(self, *a):
        pass


def run_http(count, rng):
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 8080), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    agents = ["curl/8.5.0", "Mozilla/5.0 (X11; Linux x86_64)", "python-requests/2.32.3",
              "okhttp/4.12.0", "Java-http-client/21.0.2", "Wget/1.21.4", "PostmanRuntime/7.39.0"]
    for _ in range(count):
        method = rng.choice(["GET", "GET", "GET", "POST", "PUT", "DELETE", "HEAD", "PATCH", "OPTIONS"])
        path = "/" + rword(rng, rng.randint(1, 3))
        if rng.random() < 0.15:
            path += rng.choice(["/missing", "/old", "/broken"])
        if rng.random() < 0.4:
            path += "?" + "&".join(f"{rng.choice(WORDS)}={rng.randint(0, 999)}"
                                   for _ in range(rng.randint(1, 3)))
        host = rng.choice(["127.0.0.1:8080", "localhost:8080", f"{rword(rng, 1)}.local:8080"])
        cmd = ["curl", "-s", "-o", "/dev/null", "-X", method, "-H", f"Host: {host}",
               "-A", rng.choice(agents)]
        if method == "HEAD":
            cmd = ["curl", "-s", "-o", "/dev/null", "-I", "-H", f"Host: {host}", "-A", rng.choice(agents)]
        if rng.random() < 0.3:
            cmd += ["-H", f"Accept: {rng.choice(['application/json', 'text/html', '*/*'])}"]
        if rng.random() < 0.2:
            cmd += ["-H", f"Authorization: Bearer {rstr(rng, 16)}"]
        if method in ("POST", "PUT", "PATCH"):
            if rng.random() < 0.5:
                cmd += ["-H", "Content-Type: application/json", "--data",
                        '{"%s": %d, "name": "%s"}' % (rng.choice(WORDS), rng.randint(0, 99), rstr(rng, 6))]
            else:
                cmd += ["--data", f"{rng.choice(WORDS)}={rstr(rng, 5)}&id={rng.randint(1, 500)}"]
        cmd.append("http://127.0.0.1:8080" + path)
        run(cmd)
        time.sleep(0.02)
    srv.shutdown()


def run_dns(count, rng):
    import dns.message
    import dns.query
    import dns.rdatatype
    types = ["A", "A", "AAAA", "AAAA", "MX", "TXT", "NS", "SOA", "CNAME", "CAA"]
    for _ in range(count):
        name = rng.choice(DOMAINS)
        r = rng.random()
        if r < 0.15:
            name = f"{rstr(rng, 8)}.{name}"
        elif r < 0.35:
            name = f"www.{name}"
        q = dns.message.make_query(name, rng.choice(types),
                                   use_edns=rng.random() < 0.5, want_dnssec=rng.random() < 0.1)
        if rng.random() < 0.1:
            q.flags &= ~dns.flags.RD
        try:
            dns.query.udp(q, rng.choice(RESOLVERS), timeout=3)
        except Exception as e:
            print("dns error", e, file=sys.stderr)
        time.sleep(0.03)


def run_mqtt(count, rng):
    import paho.mqtt.client as mqtt
    for _ in range(count):
        v5 = rng.random() < 0.35
        cid = rng.choice(["", f"{rword(rng, 1)}-{rstr(rng, 4)}"]) if not v5 else f"{rword(rng, 1)}-{rstr(rng, 4)}"
        c = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=cid,
                        protocol=mqtt.MQTTv5 if v5 else mqtt.MQTTv311)
        if rng.random() < 0.3:
            c.username_pw_set(rword(rng, 1), rstr(rng, 8))
        if rng.random() < 0.2:
            c.will_set("clients/" + rword(rng, 1) + "/lwt", "offline", qos=rng.randint(0, 1), retain=True)
        keep = rng.choice([10, 30, 60, 120, 300])
        c.connect("127.0.0.1", 1883, keepalive=keep)
        c.loop_start()
        time.sleep(0.05)
        for _ in range(rng.randint(1, 3)):
            if rng.random() < 0.3:
                c.subscribe(rword(rng, 2) + rng.choice(["/#", "/+", ""]), qos=rng.randint(0, 2))
            else:
                topic = rword(rng, rng.randint(1, 4))
                payload = rng.choice([
                    str(round(rng.uniform(-10, 40), 1)),
                    '{"%s": %d}' % (rng.choice(WORDS), rng.randint(0, 1000)),
                    rng.choice(["on", "off", "open", "closed", "OK"]),
                ])
                info = c.publish(topic, payload, qos=rng.randint(0, 2), retain=rng.random() < 0.2)
                info.wait_for_publish(3)
            time.sleep(0.05)
        if rng.random() < 0.2:
            time.sleep(0.05)
            c.unsubscribe(rword(rng, 2))
        time.sleep(0.05)
        c.disconnect()
        c.loop_stop()


def run_tls(count, rng):
    names = [f"{rword(rng, 1)}.{rng.choice(DOMAINS)}" for _ in range(200)] + DOMAINS
    for _ in range(count):
        sni = rng.choice(names)
        kind = rng.random()
        if kind < 0.45:
            cmd = ["openssl", "s_client", "-connect", "127.0.0.1:4433", "-servername", sni]
            ver = rng.choice(["-tls1_2", "-tls1_3", None])
            if ver:
                cmd.append(ver)
            if ver == "-tls1_2" and rng.random() < 0.5:
                cmd += ["-cipher", rng.choice(["ECDHE-RSA-AES128-GCM-SHA256", "ECDHE-RSA-AES256-GCM-SHA384",
                                               "ECDHE-RSA-CHACHA20-POLY1305", "AES128-SHA256"])]
            if ver == "-tls1_3" and rng.random() < 0.5:
                cmd += ["-ciphersuites", rng.choice(["TLS_AES_128_GCM_SHA256", "TLS_AES_256_GCM_SHA384",
                                                     "TLS_CHACHA20_POLY1305_SHA256"])]
            if rng.random() < 0.4:
                cmd += ["-alpn", rng.choice(["h2,http/1.1", "http/1.1", "h2", "mqtt"])]
            if rng.random() < 0.3:
                cmd += ["-groups", rng.choice(["X25519", "P-256", "P-384", "X25519:P-256"])]
            run(cmd, input=b"Q\n", capture_output=True)
        elif kind < 0.75:
            cmd = ["curl", "-sk", "--max-time", "3", "-o", "/dev/null", "--resolve", f"{sni}:4433:127.0.0.1"]
            cmd.append(rng.choice(["--tlsv1.2", "--tlsv1.3", "--tlsv1.2"]))
            if rng.random() < 0.3:
                cmd += ["--tls-max", "1.2"]
            cmd.append(rng.choice(["--http1.1", "--http2"]))
            cmd.append(f"https://{sni}:4433/")
            run(cmd)
        else:
            ctx = ssl.create_default_context()
            ctx.check_hostname = False
            ctx.verify_mode = ssl.CERT_NONE
            if rng.random() < 0.5:
                ctx.maximum_version = ssl.TLSVersion.TLSv1_2
            if rng.random() < 0.4:
                ctx.set_alpn_protocols(rng.choice([["h2", "http/1.1"], ["http/1.1"], ["spdy/3", "http/1.1"]]))
            try:
                with socket.create_connection(("127.0.0.1", 4433), timeout=5) as s:
                    with ctx.wrap_socket(s, server_hostname=sni) as t:
                        t.sendall(b"GET / HTTP/1.0\r\n\r\n")
                        t.recv(100)
            except Exception as e:
                print("tls error", e, file=sys.stderr)
        time.sleep(0.03)


if __name__ == "__main__":
    kind, count, seed = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    rng = random.Random(seed)
    {"http": run_http, "dns": run_dns, "mqtt": run_mqtt, "tls": run_tls}[kind](count, rng)
    print(f"{kind}: done", file=sys.stderr)
