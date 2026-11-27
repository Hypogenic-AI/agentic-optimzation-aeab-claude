import requests, sys, time
for q in sys.argv[1:]:
    print("=== ", q)
    for attempt in range(4):
        r = requests.get("https://api.semanticscholar.org/graph/v1/paper/search",
            params={"query": q, "limit": 12, "fields": "title,year,citationCount,externalIds"}, timeout=30)
        if r.status_code == 200: break
        time.sleep(5)
    if r.status_code != 200: print("ERR", r.status_code); continue
    for p in r.json().get("data", []):
        print(f"{p['externalIds'].get('ArXiv','-')} | {p['year']} | c={p['citationCount']} | {p['title']}")
    time.sleep(3)
