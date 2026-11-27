import arxiv, sys, json
client = arxiv.Client(page_size=15, delay_seconds=3, num_retries=3)
out = []
for q in sys.argv[1:]:
    print("=== ", q)
    try:
        for r in client.results(arxiv.Search(query=q, max_results=12, sort_by=arxiv.SortCriterion.Relevance)):
            print(f"{r.get_short_id()} | {r.published.year} | {r.title}")
    except Exception as e:
        print("ERR", e)
