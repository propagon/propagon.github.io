"""Fetch the GitHub Discussions of propagon/propagon into data/forum.json for /forum/.

Run by .github/workflows/forum.yml every 30 minutes (and by hand with workflow_dispatch).
Needs a token in GITHUB_TOKEN (the workflow's own token can read public discussions).

    GITHUB_TOKEN=... python3 tools/fetch_forum.py

The file only changes when a discussion, comment count or category changes, so the
workflow commits only then.
"""
import json
import os
import sys
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "forum.json"
OWNER, REPO = "propagon", "propagon"
EXCERPT = 420

QUERY = """
query($owner: String!, $repo: String!, $after: String) {
  repository(owner: $owner, name: $repo) {
    discussionCategories(first: 25) { nodes { name emoji slug description isAnswerable } }
    discussions(first: 100, after: $after, orderBy: {field: UPDATED_AT, direction: DESC}) {
      pageInfo { hasNextPage endCursor }
      nodes {
        number title url createdAt updatedAt bodyText closed locked isAnswered upvoteCount
        author { login avatarUrl url }
        category { name emoji slug }
        comments { totalCount }
        labels(first: 10) { nodes { name color } }
      }
    }
  }
}"""


def gql(token, variables):
    req = urllib.request.Request(
        "https://api.github.com/graphql",
        data=json.dumps({"query": QUERY, "variables": variables}).encode(),
        headers={"Authorization": f"bearer {token}", "Content-Type": "application/json",
                 "User-Agent": "propagon-forum-sync"})
    with urllib.request.urlopen(req, timeout=60) as r:
        out = json.load(r)
    if out.get("errors"):
        raise SystemExit(f"GraphQL errors: {out['errors']}")
    return out["data"]["repository"]


def emoji(s):
    # GitHub returns category emoji as shortcodes such as ":speech_balloon:"
    table = {":mega:": "📣", ":speech_balloon:": "💬", ":bulb:": "💡", ":ballot_box:": "🗳️",
             ":pray:": "🙏", ":raised_hands:": "🙌"}
    return table.get(s, s if s and not s.startswith(":") else "")


def main():
    token = os.environ.get("GITHUB_TOKEN")
    if not token:
        sys.exit("set GITHUB_TOKEN")
    discussions, after, cats = [], None, []
    while True:
        repo = gql(token, {"owner": OWNER, "repo": REPO, "after": after})
        cats = repo["discussionCategories"]["nodes"]
        page = repo["discussions"]
        for d in page["nodes"]:
            body = " ".join((d["bodyText"] or "").split())
            a = d["author"] or {"login": "ghost", "avatarUrl": "", "url": "https://github.com/ghost"}
            discussions.append(dict(
                number=d["number"], title=d["title"], url=d["url"], created=d["createdAt"],
                updated=d["updatedAt"], excerpt=body[:EXCERPT] + ("…" if len(body) > EXCERPT else ""),
                author=a["login"], avatar=a["avatarUrl"], author_url=a["url"],
                category=d["category"]["slug"], comments=d["comments"]["totalCount"],
                upvotes=d["upvoteCount"], answered=bool(d["isAnswered"]), closed=d["closed"],
                locked=d["locked"], labels=[l["name"] for l in d["labels"]["nodes"]]))
        if not page["pageInfo"]["hasNextPage"]:
            break
        after = page["pageInfo"]["endCursor"]
    discussions.sort(key=lambda d: d["created"], reverse=True)
    data = dict(repo=f"{OWNER}/{REPO}", url=f"https://github.com/{OWNER}/{REPO}/discussions",
                categories=[dict(name=c["name"], slug=c["slug"], emoji=emoji(c["emoji"]),
                                 description=c["description"], answerable=c["isAnswerable"]) for c in cats],
                discussions=discussions)
    old = json.loads(OUT.read_text()) if OUT.exists() else {}
    old.pop("synced", None)
    if old == data:
        print("no change")
        return
    data["synced"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    OUT.write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n")
    print(f"{len(discussions)} discussions written")


if __name__ == "__main__":
    main()
