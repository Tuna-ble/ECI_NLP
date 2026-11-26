"""Authorize Drive on a local desktop; save refresh credentials outside the repo.

Run with Python 3.7+: python -m models.ilif.scripts.authorize_kaggle_drive
    --client-json /path/to/desktop-client.json
Never run this helper in a public notebook or copy its output into chat.
"""
import argparse
import base64
import hashlib
import json
import os
from pathlib import Path
import secrets
import time
import urllib.parse
import urllib.request
import webbrowser
from http.server import BaseHTTPRequestHandler, HTTPServer

SCOPE = 'https://www.googleapis.com/auth/drive'
TOKEN_URI = 'https://oauth2.googleapis.com/token'


def save_credentials(path, client, response):
    if not response.get('refresh_token'):
        raise RuntimeError('Google did not return a refresh token; authorize again with consent')
    value = dict(type='authorized_user', client_id=client['client_id'],
                 client_secret=client['client_secret'], refresh_token=response['refresh_token'],
                 token_uri=TOKEN_URI, scopes=[SCOPE])
    path = Path(path).expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)
    # Refuse overwriting an existing credential file or following a symlink.
    descriptor = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, 'w') as stream:
        json.dump(value, stream, indent=2)
        stream.write('\n')
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--client-json', type=Path, required=True)
    parser.add_argument('--output', type=Path,
                        default=Path('~/.config/eci-nlp/kaggle-drive-oauth.json'))
    args = parser.parse_args()
    try:
        client = json.loads(args.client_json.read_text())['installed']
        assert all(isinstance(client[k], str) and client[k] for k in ('client_id', 'client_secret'))
    except Exception:
        raise SystemExit('Expected a Desktop app OAuth client JSON from Google Cloud') from None
    if args.output.expanduser().exists():
        raise SystemExit('Output already exists; select a new private output path')
    state = secrets.token_urlsafe(32)
    verifier = secrets.token_urlsafe(64)
    challenge = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest()).rstrip(b'=').decode()
    result = {}

    class Callback(BaseHTTPRequestHandler):
        def log_message(self, *unused):
            pass  # Never log the authorization code or callback URL.

        def do_GET(self):
            query = urllib.parse.parse_qs(urllib.parse.urlsplit(self.path).query)
            valid = query.get('state') == [state] and bool(query.get('code'))
            if valid:
                result['code'] = query['code'][0]
            elif query.get('state') == [state] and query.get('error'):
                result['error'] = True
            self.send_response(200 if valid else 400)
            self.end_headers()
            self.wfile.write(b'Authorization received. You may close this tab.' if valid else b'Authorization failed.')

    with HTTPServer(('127.0.0.1', 0), Callback) as server:
        server.timeout = 1
        redirect = 'http://127.0.0.1:{}/'.format(server.server_port)
        url = 'https://accounts.google.com/o/oauth2/v2/auth?' + urllib.parse.urlencode(dict(
            client_id=client['client_id'], redirect_uri=redirect, response_type='code', scope=SCOPE,
            state=state, code_challenge=challenge, code_challenge_method='S256',
            access_type='offline', prompt='consent'))
        print('Opening your local browser for Google Drive authorization…')
        if not webbrowser.open(url):
            raise SystemExit('No local browser available. Run this helper on your own desktop.')
        deadline = time.monotonic() + 300
        while not result and time.monotonic() < deadline:
            server.handle_request()
    if 'code' not in result:
        raise SystemExit('Authorization denied or timed out; no credentials saved')
    body = urllib.parse.urlencode(dict(client_id=client['client_id'], client_secret=client['client_secret'],
        code=result['code'], code_verifier=verifier, redirect_uri=redirect, grant_type='authorization_code')).encode()
    try:
        request = urllib.request.Request(TOKEN_URI, data=body)
        with urllib.request.urlopen(request, timeout=60) as response:
            tokens = json.load(response)
    except Exception:
        raise SystemExit('OAuth token exchange failed; no credentials saved') from None
    path = save_credentials(args.output, client, tokens)
    print('Saved private credentials to:', path)
    print('Copy the file contents into Kaggle Secret GOOGLE_DRIVE_OAUTH_JSON; do not print them in a notebook or send them through chat.')


if __name__ == '__main__':
    main()
