import arxiv 
import requests

def fetch_paper(query:str, max_results=1):
    search = arxiv.Search(
        query=query,
        max_results=max_results,
        sort_by=arxiv.SortCriterion.Relevance
    )
    result = []

    for r in search.results():
        result.append({
            "title": r.title,
            "summary": r.summary,
            "pdf_url": r.pdf_url
        })
    return result

def download_pdf(url, save_path = "paper.pdf"):
    response = requests.get(url)
    with open(save_path, "wb") as f:
        f.write(response.content)
    return save_path