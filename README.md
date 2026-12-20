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
- `docs/`: multi-page documentation (sidebar, search, install guide). Page content is in
  `docs/src/<slug>.html`, the menu in `docs/nav.json`. After editing either, run
  `python3 tools/build_docs.py`, which writes `docs/<slug>/index.html`, `docs/index.html` and
  the site search index. Old links like `docs/#ris` redirect to the new pages.
- Site search: a Search button in the top bar of every page (`/` or Ctrl/Cmd+K, or a link
  with `?search=cdl`). `assets/search.js` (loaded by `assets/chrome.js`) searches
  `assets/search.json`, which `tools/build_search.py` builds from the docs, the Link and
  System guides, the demos, the notebooks and the example scripts (`build_docs.py` runs it).
  Each answer shows what Propagon does, how it generates it, the syntax and a tutorial, demo or
  example. Extra words for a topic (CDL, RIS, handover, ...) go in `tools/search_aliases.json`.
  After editing `link/`, `system/` or `demos/`, run `python3 tools/build_search.py`.
  Check it with `node tools/test_search.js` (server on port 8765).
- `notebooks/`: tutorial notebooks with "Open in Colab" buttons (listed on `docs/tutorials/`).
  Edit the cells in `tools/make_notebooks.py`, then run
  `python3 tools/make_notebooks.py --run --kernel <jupyter kernel with propagon + matplotlib>`.
- `demos/`: in-browser demos. They load Pyodide + NumPy from the jsDelivr CDN and run the
  real Propagon package from `py/` (a copy of `propagon/` from github.com/propagon/propagon
  plus `py/demos.py`). After a simulator release, copy the package into `py/propagon/` and
  update `py/manifest.json`.
- `assets/`: shared stylesheet, chart helpers and the Pyodide loader.
