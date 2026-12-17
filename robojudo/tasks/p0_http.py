"""Loopback-only simulation UI. No DDS transport, file serving or shell endpoint."""
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import secrets
from urllib.parse import urlsplit, parse_qs

from .p0_protocol import Conflict, parse_json


def console(inbox, port):
    html = Path(__file__).with_name('p0_console.html').read_bytes()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass  # Do not turn state polling into a second telemetry log.

        def setup(self):
            super().setup()
            self.connection.settimeout(3)

        def reply(self, code, data):
            page = isinstance(data, bytes)
            body = data if page else json.dumps(data, allow_nan=False).encode()
            self.send_response(code)
            self.send_header('Content-Type', ('text/html' if page else 'application/json') + '; charset=utf-8')
            self.send_header('Cache-Control', 'no-store')
            self.send_header('Content-Length', str(len(body)))
            self.send_header('X-Content-Type-Options', 'nosniff')
            self.send_header('Content-Security-Policy', "default-src 'none'; connect-src 'self'; img-src 'self' data:; "
                             "script-src 'unsafe-inline'; style-src 'unsafe-inline'; frame-ancestors 'none'; base-uri 'none'")
            self.end_headers()
            self.wfile.write(body)

        def local(self):
            host = self.headers.get('Host')
            origin = self.headers.get('Origin')
            return (host in (f'127.0.0.1:{self.server.server_port}', f'localhost:{self.server.server_port}')
                    and origin in (None, 'http://' + host)
                    and self.headers.get('Sec-Fetch-Site', 'none') in ('same-origin', 'none'))

        def do_GET(self):
            if not self.local():
                return self.reply(403, {'error': 'local origin required'})
            url = urlsplit(self.path)
            if url.path == '/':
                return self.reply(200, html)
            if url.path == '/api/state':
                return self.reply(200, inbox.snapshot())
            if url.path == '/api/result':
                try:
                    seq = int(parse_qs(url.query)['id'][0])
                except (KeyError, ValueError):
                    return self.reply(400, {'error': 'numeric id required'})
                row = inbox.result(seq)
                if row:
                    return self.reply(200, row)
            self.reply(404, {'error': 'not found'})

        def do_POST(self):
            token = self.headers.get('X-Control-Token', '')
            if not (self.local() and token.isascii() and secrets.compare_digest(token, inbox.token)):
                return self.reply(403, {'error': 'invalid origin or token'})
            if self.path != '/api/command':
                return self.reply(404, {'error': 'not found'})
            if self.headers.get_content_type() != 'application/json' or self.headers.get('Transfer-Encoding'):
                return self.reply(415, {'error': 'JSON only'})
            try:
                n = int(self.headers.get('Content-Length', '0'))
                if not 0 < n <= 4096:
                    return self.reply(413, {'error': 'expected 1 to 4096 bytes'})
                seq = inbox.submit(parse_json(self.rfile.read(n)))
            except (ValueError, RecursionError, OverflowError) as exc:
                return self.reply(400, {'error': str(exc)})
            except Conflict as exc:
                return self.reply(409, {'error': str(exc)})
            self.reply(202, {'id': seq, 'phase': 'PENDING'})

    return ThreadingHTTPServer(('127.0.0.1', port), Handler)
