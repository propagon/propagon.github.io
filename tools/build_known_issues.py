"""Build docs/src/known-issues.html ("Which version?") from data/known-issues.json: which version to
install, what each version on PyPI corrected, and the known errors that are still in it.

    python3 tools/build_known_issues.py        (tools/build_docs.py runs it)

After a simulator release, add the version to "releases" in data/known-issues.json (version, date on PyPI,
title), set "fixed" of every issue that it corrects, and add the issues that were found. The build stops while
the version in docs/nav.json is missing there, so that no release goes on the website without it.
"""
import datetime
import html
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "known-issues.json"
OUT = ROOT / "docs" / "src" / "known-issues.html"
KINDS = {"wrong": "Wrong results", "stops": "Stops with an error", "limit": "Limit"}
SECURE = "9.1.1"            # first version with the security corrections
NEWEST = 10                 # versions listed right away; the older ones are folded


def key(v):
    return tuple(int(x) for x in v.split("."))


def check(d):
    """The mistakes in the data, as a list of messages."""
    vs = [r["version"] for r in d["releases"]]
    out = [] if vs == sorted(set(vs), key=key) else ["releases are not in order, or one is there twice"]
    nav = json.loads((ROOT / "docs" / "nav.json").read_text(encoding="utf-8"))["version"]
    if nav not in vs:
        out.append(f"version {nav} (docs/nav.json) is missing in releases: add it, and set 'fixed' of what it corrects")
    ids = [i["id"] for i in d["issues"]]
    out += [f"id {x} is there twice" for x in set(ids) if ids.count(x) > 1]
    for i in d["issues"]:
        for k in ("from", "fixed"):
            if i[k] is not None and i[k] not in vs:
                out.append(f"{i['id']}: {k} {i[k]} is not a version in releases")
        if i["kind"] not in KINDS:
            out.append(f"{i['id']}: unknown kind {i['kind']}")
        if i["fixed"] and key(i["fixed"]) <= key(i["from"]):
            out.append(f"{i['id']}: corrected before it began")
    return out


def date(s):
    d = datetime.date.fromisoformat(s)
    return f"{d.day} {d:%b %Y}"


def span(i, vs):
    last = vs[vs.index(i["fixed"]) - 1] if i["fixed"] else None
    if not i["fixed"]:
        return f'Since {i["from"]}, still in {vs[-1]}'
    return (f'In {i["from"]}' if last == i["from"] else f'In {i["from"]} to {last}') + f', corrected in {i["fixed"]}'


def issue_html(i, vs):
    a, b = vs.index(i["from"]), vs.index(i["fixed"]) if i["fixed"] else len(vs)
    do = f'\n<p><b>What to do:</b> {i["do"]}</p>' if i.get("do") else ""
    return (f'<div class="ki" id="{i["id"]}" data-a="{a}" data-b="{b}" data-kind="{i["kind"]}">\n'
            f'<p class="ki-m"><span class="ki-k {i["kind"]}">{KINDS[i["kind"]]}</span>{i["area"]} · {span(i, vs)}</p>\n'
            f'<h3>{i["title"]}</h3>\n<p>{i["effect"]}</p>\n<p><b>Matters if:</b> {i["affects"]}</p>{do}\n</div>')


def row(n, d, vs):
    r, v = d["releases"][n], vs[n]
    here = [i for i in d["issues"] if vs.index(i["from"]) <= n and (not i["fixed"] or vs.index(i["fixed"]) > n)]
    errors = sum(i["kind"] != "limit" for i in here)
    fixed = [f'<a href="#{i["id"]}">{i["title"]}</a>' for i in d["issues"] if i["fixed"] == v]
    if v == SECURE:
        fixed.append('<a href="#security">Security corrections</a>')
    what = f'<p class="ki-c">Corrected:</p><ul><li>{"</li><li>".join(fixed)}</li></ul>' if fixed else ""
    return (f'<tr><td><b>{v}</b><br><span class="ki-d">{date(r["date"])}</span></td><td>{html.escape(r["title"])}{what}</td>'
            f'<td><a href="?v={v}#your-version" data-v="{n}">{errors} {"error" if errors == 1 else "errors"}</a></td></tr>')


def page(d):
    vs = [r["version"] for r in d["releases"]]
    new, last = vs[-1], len(vs) - 1
    issues = sorted(d["issues"], key=lambda i: (i["fixed"] is not None, [-x for x in key(i["fixed"] or "0.0.0")],
                                                list(KINDS).index(i["kind"])))
    now = [i for i in issues if not i["fixed"]]
    n_err = sum(i["kind"] != "limit" for i in now)
    only = "" if any(i["from"] == new for i in now) else ", and we know of no error that only the newest one has"
    options = "".join(f'<option value="{n}">{v}{" (newest)" if n == last else ""}</option>' for n, v in reversed(list(enumerate(vs))))
    head = "<table class=\"ki-t\"><thead><tr><th>Version</th><th>What is new, and which errors it corrected</th><th>Known errors in it</th></tr></thead><tbody>\n"
    rows = [row(n, d, vs) for n in range(last, -1, -1)]
    return f'''<p class="lead-s">What each version of Propagon corrected, and which known errors are still in it, so that you can decide which one to install.</p>
<div class="callout">
<b>Which version should I install?</b>
<p><b>The newest one, {new}.</b> A new version corrects errors of the older ones{only}. It has {n_err} known {"error" if n_err == 1 else "errors"} and {len(now) - n_err} known limits, listed below.</p>
<pre><code>python -m pip install --upgrade propagon</code></pre>
<p><b>In the middle of a study?</b> Choose your version below. If nothing in the list concerns what you use, you can stay on it until you are done, so that your numbers stay comparable. If something does, update and compute those results again.</p>
<p>This prints the version you have: <code>python -c "import propagon; print(propagon.__version__)"</code></p>
</div>

<h2 id="your-version">Known errors in your version</h2>
<div class="ki-f" hidden><label for="ki-v">Your version</label> <select id="ki-v">{options}<option value="">All versions</option></select><p id="ki-n" role="status"></p></div>
<p><b>Wrong results</b> means that numbers are wrong without a warning. A <b>limit</b> is something that a version leaves out or only approximates. Each entry says for whom it matters.</p>
<div id="ki-list">
{chr(10).join(issue_html(i, vs) for i in issues)}
</div>

<h2 id="versions">Every version</h2>
<p>All versions on PyPI, newest first. Install one of them with its number, for example <code>pip install propagon=={new}</code>. Smaller corrections are in the <a href="https://github.com/propagon/propagon/blob/main/CHANGELOG.md">changelog</a>.</p>
{head}{chr(10).join(rows[:NEWEST])}
</tbody></table>
<details class="ki-old"><summary>{len(rows) - NEWEST} older versions</summary>
{head}{chr(10).join(rows[NEWEST:])}
</tbody></table>
</details>
<p>Two releases on GitHub hold another version than their name says: <b>v2.0.0</b> holds 1.13.0, and <b>v2.4.0</b> holds 2.5.0. Neither 2.0.0 nor 2.4.0 is on PyPI. Numbers that are missing in the table, such as 2.10.0, came out together with the next version.</p>

<h2 id="libraries">The city libraries</h2>
<p>The <a href="../../atlas/">scenario library</a> holds channels that were traced once, so a newer version of Propagon does not change its files. Library 3 (from 9.3.1) holds all 608 places, made again with 9.3.0: the corners of <a href="#corner-angles">8.0.0</a> and the scattering of <a href="#strong-scattering">9.1.0</a> are corrected in it, and building heights come from open data where there are any. What remains:</p>
<ul>
<li><b>Assumed heights.</b> 15 % of the buildings keep an assumed 10 m. In 150 places at least half of them do, most of them in China, Turkey, Iran and Russia, and in 79 places all of them. <a href="../scenario-library/#heights">The share for each place</a>.</li>
<li><b>Users without any path.</b> With real heights, more users stand in deep shadow, and the tracer stops after two reflections. At 28 GHz the share of users without a path rose most in Osaka Umeda (0.4 to 31 %), Paris La Défense (4 to 14 %), Fez (4 to 10 %) and Yokohama (1 to 7 %).</li>
<li><b>Paths off a wall and the ground</b> are looked for as <a href="#wall-ground">this limit</a> says. The library traces the users in groups of 500, and 1,800 of its links, traced again with every wall, gave the same paths.</li>
</ul>
<p>Libraries 1 and 2 stay as they were, so that results made with them can be checked. Their buildings without a height in the map are 10 m high (60 % of the buildings in library 1, 89 % in library 2), and they were traced before the corrections of 8.0.0 and 9.1.0: out of sight, 11 to 13 % of their links change by more than 1 dB with both. <a href="../scenario-library-2/">The earlier libraries</a>, and how to open their files.</p>

<h2 id="security">Security</h2>
<p>Versions before {SECURE} lack security corrections in the parts that receive data from outside or show it in a page. Update to {SECURE} or newer, above all if you use the live twin, hardware in the loop, or 3D views of scenes that you got from others.</p>

<h2 id="corrections-to-notes">A correction to the release notes</h2>
<p>The notes of 9.2.0 say that <code>LandWave</code> agrees with the exact field over flat metal "within 0.07 dB". The number is right, the unit is not: 0.07 is the largest difference of the field itself, as a plain number. The code is not affected.</p>

<h2 id="report">Found an error?</h2>
<p>Please <a href="https://github.com/propagon/propagon/issues">open an issue</a> with your version and the shortest script that shows it. If it could be misused against others, leave the details out and ask for a private way to send them. We add confirmed errors to this page.</p>
<script>
(() => {{
  const versions = {json.dumps(vs)}, secure = {vs.index(SECURE)}, last = versions.length - 1;
  const sel = document.getElementById('ki-v'), note = document.getElementById('ki-n'), all = [...document.querySelectorAll('.ki')];
  const count = (n, one, many) => n + ' ' + (n === 1 ? one : many);
  const show = v => {{
    sel.value = v;
    let errors = 0, limits = 0;
    for (const k of all) {{
      k.hidden = v !== '' && !(+k.dataset.a <= +v && +v < +k.dataset.b);
      if (!k.hidden) k.dataset.kind === 'limit' ? limits++ : errors++;
    }}
    note.textContent = (v === '' ? 'All versions: ' : versions[v] + ' has ') + count(errors, 'known error', 'known errors') + ' and ' + count(limits, 'known limit', 'known limits') + '.'
      + (v !== '' && +v < secure ? ' It also lacks the security corrections of ' + versions[secure] + '.' : '')
      + (v !== '' && +v < last ? ' The newest version is ' + versions[last] + '.' : '');
  }};
  const put = v => {{ show(v); const u = new URL(location.href); u.searchParams.set('v', v === '' ? 'all' : versions[v]); history.replaceState(null, '', u); }};
  // a link to one entry shows it, whatever version is chosen
  const target = () => {{
    const k = all.find(x => '#' + x.id === location.hash);
    if (k) {{ if (k.hidden) show(''); k.scrollIntoView({{ behavior: 'instant' }}); }}
  }};
  const asked = new URLSearchParams(location.search).get('v');
  document.querySelector('.ki-f').hidden = false;
  show(asked === 'all' ? '' : String(versions.includes(asked) ? versions.indexOf(asked) : last));
  sel.addEventListener('change', () => put(sel.value));
  for (const a of document.querySelectorAll('.ki-t a[data-v]')) a.addEventListener('click', e => {{
    e.preventDefault(); put(a.dataset.v); document.getElementById('your-version').scrollIntoView();
  }});
  for (const a of document.querySelectorAll('a[href^="#"]')) a.addEventListener('click', () => setTimeout(target));
  addEventListener('hashchange', target);
  target();
  if (location.hash) addEventListener('load', () => document.fonts.ready.then(target));      // the fonts move the page
}})();
</script>
'''


def main():
    d = json.loads(DATA.read_text(encoding="utf-8"))
    errors = check(d)
    if errors:
        print("data/known-issues.json:\n  " + "\n  ".join(errors))
        sys.exit(1)
    OUT.write_text(page(d), encoding="utf-8")
    print(f"known issues: {len(d['issues'])} in {len(d['releases'])} versions")


if __name__ == "__main__":
    main()
