"""Downloads the WikiText-2 test split to data/wiki.test.txt."""
from pathlib import Path

from datasets import load_dataset

rows = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
Path("data").mkdir(exist_ok=True)
Path("data/wiki.test.txt").write_text("".join(rows["text"]), encoding="utf-8")
print("Saved data/wiki.test.txt")
