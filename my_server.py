# pip install "mcp<2" newsapi-python requests beautifulsoup4

import json
import os
import sqlite3
from bs4 import BeautifulSoup
from mcp.server.fastmcp import FastMCP
from newsapi import NewsApiClient  # News from US mostly
import requests
from dotenv import load_dotenv
load_dotenv()


mcp = FastMCP("Assistant Server")


@mcp.tool()
def get_student_grade(student_id: int) -> str:
    """Fetch the grade for a given student ID."""
    database = {101: "A+", 102: "B", 103: "A-"}
    return f"Student {student_id} grade is {database.get(student_id, 'not found')}"


@mcp.tool()
def bbc() -> dict:
    """Get the top news headlines, timestamps, and first paragraphs from bbc.com/news/world."""
    url = "https://www.bbc.com/news/world"
    try:
        response = requests.get(
            url, headers={"User-Agent": "Mozilla/5.0"}, timeout=10
        )
        response.raise_for_status()
        page_soup = BeautifulSoup(response.text, "html.parser")

        container = page_soup.find("div", {"data-testid": "alaska"})
        if not container:
            return {"error": "BBC Error: Could not find the news container on the page."}

        cards = container.find_all("div", recursive=False)
        if not cards:
            cards = container.find_all(
                "div", class_=lambda c: c and "ContainerStyled" in c
            )

        hed = []
        time = []
        par = []
        seen_heads = set()
        i = 1

        for card in cards:
            head_tag = card.find("h2")
            if not head_tag:
                continue

            head_text = head_tag.get_text(strip=True)
            if not head_text or head_text in seen_heads:
                continue
            seen_heads.add(head_text)

            time_tag = card.find(
                lambda tag: tag.name == "span"
                and "metadata-lastupdated" in str(tag.get("data-testid", ""))
            ) or card.find(
                lambda tag: tag.name == "div"
                and any("MetadataStyled" in c for c in (tag.get("class") or []))
            )
            para_tag = card.find("p")

            head = f"{i}. {head_text}"
            tim = time_tag.get_text(strip=True) if time_tag else "N/A"
            para = para_tag.get_text(strip=True) if para_tag else ""

            hed.append(head)
            time.append(tim)
            par.append(para)
            i += 1

        if not hed:
            return {"error": "No BBC headlines found."}

        news_dict = {
            "Headline": hed,
            "News_Time": time,
            "Article": par,
        }
        return news_dict
    except Exception as e:
        return {"error": f"BBC Error: {e}"}


@mcp.tool()
def news() -> str:
    """Getting the Top News from NewsAPI.org"""
    newsapi = NewsApiClient(api_key=os.getenv("NEWS_API_KEY", ""))
    top = newsapi.get_top_headlines()

    nws = []
    for article in top.get("articles", []):
        ipt = {
            "Title": article.get("title"),
            "Author": article.get("author"),
            "Description": article.get("description"),
            "Published At": article.get("publishedAt"),
            "Content": article.get("content"),
        }
        nws.append(ipt)

    return json.dumps(nws, indent=4)


@mcp.tool()
def weather(city: str) -> str:
    """Fetch current weather for a given city."""
    api = os.getenv("WEATHER_API_KEY", "")
    data = requests.get(
        "http://api.weatherapi.com/v1/current.json?key=" + api + "&q=" + city
    )
    data = data.json()

    head = ["name", "region", "country", "localtime"]
    keys = [
        "last_updated",
        "temp_c",
        "wind_kph",
        "humidity",
        "feelslike_c",
        "chance_of_rain",
    ]
    output = []

    for ky, vl in data["location"].items():
        if ky in head:
            output.append(str(ky) + "=" + str(vl))

    for ky, vl in data["current"].items():
        if ky in keys:
            output.append(str(ky) + "=" + str(vl))

    return "\n".join(output)


# SQLITE3
_demo_db = sqlite3.connect(":memory:", check_same_thread=False)
_demo_db.execute("CREATE TABLE students (id INTEGER, name TEXT, grade TEXT)")
_demo_db.executemany(
    "INSERT INTO students VALUES (?, ?, ?)",
    [(101, "Aisha", "A+"), (102, "Rahul", "B"), (103, "Meera", "A-")],
)
_demo_db.commit()


@mcp.tool()
def run_sql_query(query: str) -> str:
    """Run a SQL SELECT statement against the demo 'students' table

    (columns: id, name, grade) and return the matching rows as JSON.
    """
    try:
        cursor = _demo_db.execute(query)
        rows = cursor.fetchall()
        columns = [d[0] for d in cursor.description]
        return json.dumps([dict(zip(columns, row)) for row in rows], indent=2)
    except Exception as e:
        return f"SQL Error: {e}"


@mcp.tool()
def search_wiki(query: str) -> str:
    """Search Wikipedia for a topic."""
    try:
        url = f"https://en.wikipedia.org/w/api.php?action=query&list=search&srsearch={query}&format=json"
        res = requests.get(
            url, headers={"User-Agent": "StudentAssistant/1.0"}
        ).json()
        results = [
            item["title"]
            + ": "
            + item["snippet"]
            .replace('<span class="searchmatch">', "")
            .replace("</span>", "")
            for item in res.get("query", {}).get("search", [])[:4]
        ]
        return "\n\n".join(results) or "No results found."
    except Exception as e:
        return f"Error: {e}"


@mcp.tool()
def fetch_webpage(url: str) -> str:
    """Fetch the raw text content of a webpage (first ~3000 characters)."""
    try:
        response = requests.get(
            url, headers={"User-Agent": "Mozilla/5.0"}, timeout=10
        )
        return response.text[:3000]
    except Exception as e:
        return f"Fetch Error: {e}"


if __name__ == "__main__":
    mcp.run(transport="stdio")
