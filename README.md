# Propagon website

Launch site for **Propagon**, the open-source Python channel model simulator for 6G.
Powered by JuliaSpace LLC.

## Go live with GitHub Pages
1. Push these files to the root of the `main` branch.
2. Repo **Settings → Pages → Build and deployment**: Source = *Deploy from a branch*, Branch = `main` / `(root)`.
3. The site appears at https://propagon.github.io within a minute or two.

## Custom domain (optional)
Add a file named `CNAME` containing the domain (e.g. `propagon.org`), then point the
domain's DNS at GitHub Pages (CNAME record to `<user>.github.io`).

## Files
- `index.html`: the whole site (no build step)
- `404.html`: not-found page
- `.nojekyll`: serve files as-is

## Docs and live demos
- `docs/`: documentation for the finished modules.
- `demos/`: in-browser demos. They load Pyodide + NumPy from the jsDelivr CDN and run the
  real Propagon package from `py/` (a copy of `propagon/` from github.com/propagon/propagon
  plus `py/demos.py`). After a simulator release, copy the package into `py/propagon/` and
  update `py/manifest.json`.
- `assets/`: shared stylesheet, chart helpers and the Pyodide loader.
