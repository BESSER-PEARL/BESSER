# All-in-one image

The editor, the backend and the modeling agent in one container, behind nginx on
port 80. The `all-in-one` target of the root `Dockerfile` builds it; the
`Publish all-in-one image` workflow pushes it to `ghcr.io/besser-pearl/besser`.

```bash
docker run -p 8080:80 -v besser-data:/data ghcr.io/besser-pearl/besser
```

How to run, configure and build it: `docs/source/web_editor_all_in_one.rst`.

- `nginx.conf`: routes `/` to the editor (8080), `/besser_api` to the backend
  (9000) and `/agent` to the agent WebSocket (8765).
- `entrypoint.sh`: rewrites the editor's built-in `http://localhost:8080` to
  `PUBLIC_URL`, starts the four processes and stops them all when one exits.
