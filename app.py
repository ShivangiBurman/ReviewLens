import os
import json
import time
import random
import requests
from bs4 import BeautifulSoup
from flask import Flask, render_template, request, redirect, flash
from groq import Groq
import os
from dotenv import load_dotenv

load_dotenv()

app = Flask(__name__)
app.secret_key = os.urandom(24)

MODEL_ID = "llama-3.3-70b-versatile"

# Initialize Groq client
API_KEY = os.getenv("GROQ_API_KEY")
client = Groq(api_key=API_KEY)

# Global review storage
reviews_list = []

def is_quota_error(error):
    """Check if the error is a quota exceeded error"""
    error_str = str(error).lower()
    return 'quota' in error_str or '429' in error_str or 'rate limit' in error_str

def make_api_request_with_retry(prompt, max_retries=3, json_mode=True):
    """Make API request with retry logic"""
    for attempt in range(max_retries):
        try:
            kwargs = {
                "model": MODEL_ID,
                "messages": [{"role": "user", "content": prompt}],
            }
            if json_mode:
                kwargs["response_format"] = {"type": "json_object"}

            response = client.chat.completions.create(**kwargs)
            return response.choices[0].message.content
        except Exception as e:
            error_str = str(e)

            if is_quota_error(e):
                if attempt < max_retries - 1:
                    wait_time = (2 ** attempt) + random.uniform(0, 1)
                    print(f"Rate limit hit, waiting {wait_time:.2f}s... (Attempt {attempt + 1}/{max_retries})")
                    time.sleep(wait_time)
                else:
                    raise Exception(f"Rate limit exceeded after {max_retries} attempts: {error_str}")

            elif attempt < max_retries - 1:
                print(f"Attempt {attempt + 1} failed: {error_str[:100]}, retrying...")
                time.sleep(1)
            else:
                raise Exception(f"Failed after {max_retries} attempts: {error_str}")

def scrape_page_text(url):
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
    }
    try:
        response = requests.get(url, headers=headers, timeout=10)
        soup = BeautifulSoup(response.text, "html.parser")
        return soup.get_text(separator=" ", strip=True)[:10000]
    except Exception as e:
        print(f"Scraping error: {e}")
        return ""

@app.route("/")
def index():
    return render_template("index.html", reviews=reviews_list, summary=None, counts=None)

@app.route("/add_review", methods=["POST"])
def add_review():
    global reviews_list
    user_input = request.form.get("review")

    if not user_input:
        return redirect("/")

    if "\n" in user_input:
        reviews_list = [r.strip() for r in user_input.split("\n") if r.strip()]
        return redirect("/")

    raw_text = scrape_page_text(user_input)

    if not raw_text:
        reviews_list = ["Failed to retrieve page or no readable content found."]
        return redirect("/")

    prompt = f"""
    From the following webpage text extract ONLY user reviews.
    Ignore menus, ads, descriptions and unrelated content.
    Return ONLY a JSON object with a key "reviews" containing an array of review strings.
    Webpage text:
    {raw_text}
    """

    try:
        response_text = make_api_request_with_retry(prompt, json_mode=False)

        # Strip markdown code fences if present
        clean = response_text.strip()
        if clean.startswith("```"):
            clean = clean.split("```")[1]
            if clean.startswith("json"):
                clean = clean[4:]
        clean = clean.strip()

        extracted = json.loads(clean)

        reviews = extracted.get("reviews", [])
        if isinstance(reviews, list) and len(reviews) > 0:
            reviews_list = reviews[:30]
        else:
            reviews_list = ["Could not clearly extract reviews from this page."]

    except Exception as e:
        reviews_list = [f"AI extraction error: {str(e)}"]
        print(f"Extraction error: {str(e)}")

    return redirect("/")

@app.route("/summarize", methods=["POST"])
def summarize():
    global reviews_list

    if not reviews_list:
        return render_template(
            "index.html",
            reviews=reviews_list,
            summary="No reviews available for analysis.",
            counts=None
        )

    reviews_for_ai = reviews_list[:30]

    prompt = f"""
    You are an AI review analyst that analyzes reviews of products, movies, apps, services and other items.
    Analyze these user reviews:
    {reviews_for_ai}
    Tasks:
    1 Count positive reviews
    2 Count negative reviews
    3 Identify the main strengths mentioned
    4 Identify common complaints
    5 Write a clear item summary within 100 words
    6 State whether the item is recommended or not
    Return ONLY a JSON object in this exact format:
    {{
    "positive_count": number,
    "negative_count": number,
    "summary_text": "summary including strengths, complaints and recommendation"
    }}
    """

    try:
        response_text = make_api_request_with_retry(prompt)
        result = json.loads(response_text)

        counts = {
            "pos": result.get("positive_count", 0),
            "neg": result.get("negative_count", 0)
        }
        summary_text = result.get("summary_text", "")

        return render_template(
            "index.html",
            reviews=reviews_list,
            summary=summary_text,
            counts=counts
        )

    except Exception as e:
        error_msg = str(e)
        if is_quota_error(e):
            summary = f"Rate limit reached. Please wait a moment before trying again. Details: {error_msg}"
        else:
            summary = f"Analysis error: {error_msg}"

        return render_template(
            "index.html",
            reviews=reviews_list,
            summary=summary,
            counts=None
        )

if __name__ == "__main__":
    app.run(debug=True)