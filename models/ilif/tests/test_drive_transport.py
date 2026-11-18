"""Exercise a real multi-chunk upload against Drive's 308 response protocol."""
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch

from models.ilif.scripts.colab_durable import build_drive_service


class DriveTransportTests(unittest.TestCase):
    def test_resumable_308_without_location_reaches_upload_client(self):
        from google.auth.credentials import AnonymousCredentials
        from googleapiclient.http import HttpRequest, MediaFileUpload

        chunks = []

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                self.rfile.read(int(self.headers.get('Content-Length', '0')))
                self.send_response(200)
                self.send_header('Location', 'http://127.0.0.1:{}/upload'.format(self.server.server_port))
                self.send_header('Content-Length', '0')
                self.end_headers()

            def do_PUT(self):
                chunks.append(self.rfile.read(int(self.headers['Content-Length'])))
                complete = len(chunks) == 2
                payload = b'{"id":"verified-upload"}' if complete else b''
                self.send_response(200 if complete else 308)
                if not complete:
                    self.send_header('Range', 'bytes=0-262143')
                    # Deliberately no Location: Drive uses 308 Resume Incomplete.
                self.send_header('Content-Length', str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

        server = HTTPServer(('127.0.0.1', 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with patch('googleapiclient.discovery.build', side_effect=lambda *a, **kw: kw['http']):
                transport = build_drive_service(AnonymousCredentials())
            with tempfile.TemporaryDirectory() as temporary:
                path = Path(temporary) / 'snapshot.tar'
                data = b'a' * (256 * 1024) + b'b' * 17
                path.write_bytes(data)
                media = MediaFileUpload(str(path), chunksize=256 * 1024, resumable=True)
                request = HttpRequest(transport, lambda resp, body: body,
                                      'http://127.0.0.1:{}/start'.format(server.server_port),
                                      method='POST', body=b'{}', resumable=media)
                progress, result = request.next_chunk()
                self.assertIsNone(result)
                self.assertEqual(progress.resumable_progress, 256 * 1024)
                _, result = request.next_chunk()
                self.assertEqual(result, b'{"id":"verified-upload"}')
                self.assertEqual(b''.join(chunks), data)
                media.stream().close()
        finally:
            server.shutdown()
            server.server_close()
            thread.join()


if __name__ == '__main__':
    unittest.main()
