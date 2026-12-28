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
- `index.html`: the home page (written by hand)
- `releases/`: the Releases page: timeline, versions, release history, plan, downloads and citation. Written by hand
  except for the release history and the newest version number, which `python3 tools/build_progress.py
  ../propagon/CHANGELOG.md` writes after a simulator release (also on the home page and in the docs). Each step is
  "Done", "In progress" or "Planned"; `tools/check_roadmap.py` checks that its label, mark and table agree.
- `404.html`: not-found page
- `.nojekyll`: serve files as-is

## Docs and live demos
- `docs/`: multi-page documentation (sidebar, search, install guide). Page content is in
  `docs/src/<slug>.html`, the menu in `docs/nav.json`. After editing either, run
  `python3 tools/build_docs.py`, which writes `docs/<slug>/index.html`, `docs/index.html` and
  the site search index, then checks every internal link and anchor of the site
  (`tools/check_links.py`; the build fails on a broken link). Old links like `docs/#ris`
  redirect to the new pages.
- The Propagon Link and Propagon System guides are docs pages too (`docs/src/link-*.html`,
  `docs/src/system-*.html`, folding groups in the sidebar). `/link/` and `/system/` keep the
  live demos; their old guide anchors (`link/#use-coding`, `system/#mobility`, ...) redirect to
  the docs pages through `data-redirects` (handled by `assets/chrome.js`).
- "Which version?" (`docs/known-issues/`) is made from `data/known-issues.json` by `tools/build_known_issues.py` (run by
  `build_docs.py`): the versions on PyPI, what each corrected and which known errors are still in it. After a simulator
  release, add the version there, set `fixed` of the issues it corrects and add new ones. The build stops until the
  version in `docs/nav.json` is in that file.
- Navigation has one source. The top-bar menus are in `docs/menu.json`; `tools/build_menu.py` (run by
  `build_docs.py`) writes them to `assets/menu.json`, updates the header of the hand-written pages and
  fails on a dead link. The tabs of the docs are `sections` in `docs/nav.json`; each page group names
  its `section` (default `guides`). The API modules are grouped by `docs/api-topics.json`; a new module
  that is in no topic shows under "More modules" until it is added there. A demo's name in the list on
  top of the demo pages is its `data-name`, or else its small label.
- API reference (`docs/api/`): generated from the docstrings of the simulator by
  `python3 tools/build_api.py --src ../propagon` (reads the code with `ast`, imports nothing),
  which writes `docs/src/api/*.html`, `docs/nav-api.json`, `docs/api-search.json` and
  `docs/api-xref.json`. Run it after a simulator release, then `build_docs.py`.
- Tutorials for every release (`docs/tutorials/<id>/`, `notebooks/tutorials/`): generated from
  the example scripts of the simulator by `python3 tools/build_tutorials.py --src ../propagon`;
  add `--run` to execute scripts whose code changed and store what they print in
  `data/tutorials/` (the list of releases and scripts is at the top of the tool). New release:
  add its line there, run with `--run --only <id>`, then `build_docs.py`.
- Site search: a Search button in the top bar of every page (`/` or Ctrl/Cmd+K, or a link
  with `?search=cdl`). `assets/search.js` (loaded by `assets/chrome.js`) searches
  `assets/search.json`, which `tools/build_search.py` builds from the docs (Link and System
  included), the API reference, the demos, the notebooks and the example scripts
  (`build_docs.py` runs it).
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
- Two docs pages are built from data files of the simulator: `python3 tools/build_cross_tool.py --src
  ../propagon` ("Four tools, one scenario", also the script behind the demo `#crosstool`) and
  `python3 tools/build_generator_checklist.py --src ../propagon`.
- `assets/`: shared stylesheet, chart helpers and the Pyodide loader. Browsers may keep a file for ten minutes, so
  `tools/build_versions.py` (run by `build_docs.py`) puts a version made from the content of each script and style
  sheet into its address. Run it after editing one of them, or visitors may see the old one for a while.
- `mobile/`: the phone app at `/mobile/`. Built from `mobile/` of the simulator repository, never edited here. After a
  simulator release: `cd ../propagon/mobile && npm ci && node scripts/build-web.mjs --cdn ../../propagon.github.io/mobile`.
