// A small static server for the page: /page, /src and /node_modules come from web/, /fixtures from a fixture folder. Local only
// (127.0.0.1), read only, no directory listing; a path that leaves its root is refused.
import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const web = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const TYPES = { '.html': 'text/html', '.mjs': 'text/javascript', '.js': 'text/javascript', '.json': 'application/json',
  '.wasm': 'application/wasm', '.onnx': 'application/octet-stream', '.mjb': 'application/octet-stream', '.map': 'application/json' };

export function startServer(fixtures, port = 0) {
  const roots = { page: path.join(web, 'page'), src: path.join(web, 'src'), node_modules: path.join(web, 'node_modules'),
                  fixtures: path.resolve(fixtures) };
  const server = http.createServer((req, res) => {
    const url = new URL(req.url, 'http://127.0.0.1');
    const [, top, ...rest] = decodeURIComponent(url.pathname).split('/');
    const root = roots[top];
    const file = root && path.resolve(root, ...rest);
    if (!file || !(file === root || file.startsWith(root + path.sep)) || !fs.existsSync(file) || !fs.statSync(file).isFile()) {
      res.writeHead(404).end('not found'); return;
    }
    res.writeHead(200, { 'content-type': TYPES[path.extname(file)] ?? 'application/octet-stream', 'cache-control': 'no-store' });
    fs.createReadStream(file).pipe(res);
  });
  return new Promise((resolve) => server.listen(port, '127.0.0.1', () => resolve({ server, port: server.address().port })));
}

// `node check/serve.mjs FIXTURES [PORT]`: serve the page for a person to open (the drivers call startServer themselves).
if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  const [fixtures, port] = process.argv.slice(2);
  if (!fixtures || !fs.existsSync(path.join(fixtures, 'episodes.json'))) {
    console.error('usage: node check/serve.mjs FIXTURES [PORT]   (FIXTURES: a runs/<stamp>-browser-fixtures folder)'); process.exit(1);
  }
  const { port: bound } = await startServer(fixtures, Number(port ?? 8080));
  console.log(`serving http://127.0.0.1:${bound}/page/index.html (Ctrl-C to stop)`);
}
