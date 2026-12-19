#!/usr/bin/env python3
"""FaceLab pokretač: lokalni server (kamera radi samo na http://localhost) + otvaranje preglednika."""
import http.server, socketserver, webbrowser, os, sys, threading

PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 8765
os.chdir(os.path.dirname(os.path.abspath(__file__)))

class H(http.server.SimpleHTTPRequestHandler):
    extensions_map = {**http.server.SimpleHTTPRequestHandler.extensions_map,
                      '.mjs': 'text/javascript', '.js': 'text/javascript', '.wasm': 'application/wasm',
                      '.task': 'application/octet-stream', '.json': 'application/json'}
    def log_message(self, *a): pass

socketserver.TCPServer.allow_reuse_address = True
with socketserver.ThreadingTCPServer(('127.0.0.1', PORT), H) as srv:
    url = f'http://localhost:{PORT}/'
    print(f'FaceLab radi na {url}  (zatvori ovaj prozor ili Ctrl+C za kraj)')
    if '--no-browser' not in sys.argv:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
