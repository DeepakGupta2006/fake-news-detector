"""Download the extra public training dataset (fake_or_real_news.csv, ~30 MB)
into data/. The ISOT file (data/real_dataset.csv) is already in your project.

    python scripts/get_datasets.py
"""
import os
import urllib.request

URL = "https://raw.githubusercontent.com/lutzhamel/fake-news/master/data/fake_or_real_news.csv"
DEST = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "fake_or_real_news.csv")

if os.path.exists(DEST):
    print("Already have", DEST)
else:
    os.makedirs(os.path.dirname(DEST), exist_ok=True)
    print("Downloading ...")
    urllib.request.urlretrieve(URL, DEST)
    print("Saved", DEST)
